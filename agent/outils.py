"""Les 5 outils de l'agent : historique, dérive/SHAP, manuel (RAG), ticket, alerte."""
import json
import os
import re
import uuid
from datetime import datetime, timezone
from decimal import Decimal

import boto3

from common.explication import NOMS_CAPTEURS, contributions, top_facteurs
from common.features import CAPTEURS, FENETRE, features_fenetre

BUCKET = os.environ.get("BUCKET", "")
SNS_TOPIC_ARN = os.environ.get("SNS_TOPIC_ARN", "")
_ddb = boto3.resource("dynamodb")
_s3 = boto3.client("s3")
_sns = boto3.client("sns")
_cache = {}


# ---------- 1. historique ----------
def historique(unit):
    """État courant + évolution des capteurs sur la fenêtre de 30 cycles."""
    etat = _ddb.Table("turbofan-engine-state").get_item(Key={"unit": unit}).get("Item") or {}
    win = _ddb.Table("turbofan-engine-window").get_item(Key={"unit": unit}).get("Item")
    fen = json.loads(win["fenetre"]) if win else []
    evolution = {}
    if len(fen) >= 2:
        for s in CAPTEURS:
            debut, fin = fen[0][s], fen[-1][s]
            evolution[s] = round(100 * (fin - debut) / debut, 3) if debut else 0.0
    return {
        "unit": unit, "cycle": int(etat.get("cycle", 0)), "rul": float(etat.get("rul", -1)),
        "statut": etat.get("statut", "inconnu"), "fenetre": fen, "evolution_pct": evolution,
    }


# ---------- 2. dérive / SHAP ----------
def _modele():
    if "modele" not in _cache:
        obj = _s3.get_object(Bucket=BUCKET, Key="models/arbres.json")
        _cache["modele"] = json.loads(obj["Body"].read())
    return _cache["modele"]


def derive_shap(fenetre, n=5):
    """Explique la RUL : contribution de chaque capteur (en cycles de RUL)."""
    if len(fenetre) < FENETRE:
        return {"rul_expliquee": None, "facteurs": []}
    pred, biais, contrib = contributions(_modele(), features_fenetre(fenetre[-FENETRE:]))
    return {"rul_expliquee": round(pred, 1), "rul_moyenne_flotte": round(biais, 1),
            "facteurs": [{"capteur": s, "nom": nom, "contribution_cycles": v}
                         for s, nom, v in top_facteurs(contrib, n)]}


# ---------- 3. manuel (RAG) ----------
def _sections():
    if "sections" not in _cache:
        ici = os.path.dirname(os.path.abspath(__file__))
        chemins = [os.path.join(ici, "manuel.md"),                               # dans la Lambda
                   os.path.join(ici, "..", "rag", "manual", "manuel.md")]       # dans le repo
        texte = open(next(c for c in chemins if os.path.exists(c)), encoding="utf-8").read()
        secs = []
        for bloc in texte.split("\n## ")[1:]:
            titre = bloc.split("\n", 1)[0].strip()
            secs.append({"ref": titre.split(" ")[0], "titre": titre, "texte": "## " + bloc.strip(),
                         "capteurs": set(re.findall(r"\bs\d+\b", bloc))})
        _cache["sections"] = secs
    return _cache["sections"]


def _mots(t):
    return {m for m in re.findall(r"[a-zàâçéèêëîïôûùüÿœ0-9]+", t.lower()) if len(m) > 3}


def manuel(capteurs=(), question="", k=2):
    """Recherche les sections les plus pertinentes : capteurs en cause (poids fort) + mots de la question."""
    poids = {c: len(capteurs) - i for i, c in enumerate(capteurs)}   # 1er capteur = plus important
    q = _mots(question)
    notes = []
    for s in _sections():
        if s["ref"].startswith("GEN"):
            continue
        score = sum(poids.get(c, 0) for c in s["capteurs"]) + 0.5 * len(q & _mots(s["texte"]))
        notes.append((score, s))
    notes.sort(key=lambda x: -x[0])
    retenues = [s for sc, s in notes[:k] if sc > 0]
    gen = [s for s in _sections() if s["ref"] == "GEN-01"]
    return [{"ref": s["ref"], "titre": s["titre"], "texte": s["texte"]} for s in retenues + gen]


# ---------- 4. ticket ----------
def creer_ticket(ticket):
    ticket = dict(ticket, ticket_id=f"TCK-{datetime.now(timezone.utc):%Y%m%d}-{uuid.uuid4().hex[:6].upper()}",
                  cree_le=datetime.now(timezone.utc).isoformat(), etat="ouvert")
    item = json.loads(json.dumps(ticket), parse_float=lambda x: Decimal(str(x)))
    _ddb.Table("turbofan-tickets").put_item(Item=item)
    return ticket


# ---------- 5. alerte ----------
def alerter(ticket):
    if not SNS_TOPIC_ARN:
        return False
    capteurs = "\n".join(f"  - {f['nom']} ({f['capteur']}) : {f['contribution_cycles']:+.1f} cycles"
                         for f in ticket["capteurs_en_cause"])
    corps = (f"TICKET {ticket['ticket_id']}  |  Priorité {ticket['priorite']}\n"
             f"Moteur {ticket['unit']}  |  cycle {ticket['cycle']}  |  RUL prédite {ticket['rul']:.0f} cycles\n"
             f"Composant suspecté : {ticket['composant']}\n\n"
             f"Capteurs qui rapprochent la panne (explication du modèle) :\n{capteurs}\n\n"
             f"Analyse :\n{ticket['analyse']}\n\n"
             f"Actions recommandées :\n{ticket['actions']}\n\n"
             f"Sections du manuel : {', '.join(ticket['sections_manuel'])}\n"
             f"Rédaction : {ticket['redige_par']}")
    _sns.publish(TopicArn=SNS_TOPIC_ARN, Subject=f"[turbofan] {ticket['priorite']} - Moteur {ticket['unit']} "
                 f"- {ticket['composant']}"[:100], Message=corps)
    return True


def resume_flotte():
    items = _ddb.Table("turbofan-engine-state").scan().get("Items", [])
    par = {"vert": [], "orange": [], "rouge": []}
    for it in items:
        par.setdefault(it["statut"], []).append((int(it["unit"]), float(it["rul"])))
    return {k: sorted(v, key=lambda x: x[1]) for k, v in par.items()}


__all__ = ["historique", "derive_shap", "manuel", "creer_ticket", "alerter", "resume_flotte", "NOMS_CAPTEURS"]
