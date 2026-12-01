"""Étape E : agent IA (LangGraph) - Lambda turbofan-agent.

Deux modes :
  - ticket : {"unit": 31, "cycle": 196, "rul": 11.0, "statut": "rouge"}  (appelé par turbofan-processor)
      historique -> diagnostic (SHAP) -> manuel (RAG) -> rédaction (LLM) -> ticket + email
  - question : {"question": "Pourquoi le moteur 31 est rouge ?", "unit": 31}  (dashboard)
      contexte -> manuel (RAG) -> réponse (LLM)

LLM : Hugging Face (API compatible OpenAI). Sans HF_TOKEN, ou si le LLM échoue,
l'agent rédige avec un modèle de texte : le pipeline ne s'arrête jamais.
"""
import json
import os
import re
import urllib.request
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

import outils

HF_TOKEN = os.environ.get("HF_TOKEN", "")
HF_MODEL = os.environ.get("HF_MODEL", "Qwen/Qwen2.5-7B-Instruct")
HF_URL = "https://router.huggingface.co/v1/chat/completions"

COMPOSANTS = {"HPC-01": "Compresseur haute pression (HPC)", "FAN-01": "Soufflante (Fan)",
              "LPC-01": "Compresseur basse pression (LPC)", "HPT-01": "Turbine haute pression (HPT)",
              "LPT-01": "Turbine basse pression (LPT)"}

SYSTEME = """Tu es un ingénieur de maintenance aéronautique. Règles strictes :
- Utilise UNIQUEMENT les faits fournis (mesures, explication du modèle, extraits du manuel).
- Ne cite que des références de sections et de tâches présentes dans les extraits du manuel.
- Si une information manque, écris "non disponible" au lieu de l'inventer.
- Réponds en français, de façon concise et factuelle."""


class Etat(TypedDict, total=False):
    mode: str
    unit: int
    cycle: int
    rul: float
    question: str
    histo: dict
    diag: dict
    sections: list
    ticket: dict
    reponse: str
    llm: str


def appeler_llm(messages, max_tokens=500):
    if not HF_TOKEN:
        return None
    req = urllib.request.Request(
        HF_URL, method="POST",
        data=json.dumps({"model": HF_MODEL, "messages": messages, "max_tokens": max_tokens,
                         "temperature": 0.2}).encode(),
        headers={"Authorization": f"Bearer {HF_TOKEN}", "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.loads(r.read())["choices"][0]["message"]["content"].strip()
    except Exception as e:                    # LLM indisponible : on continue sans
        print("LLM indisponible :", e)
        return None


# ---------------- noeuds ----------------
def n_historique(e: Etat) -> Etat:
    h = outils.historique(e["unit"])
    return {"histo": h, "cycle": e.get("cycle") or h["cycle"],
            "rul": e["rul"] if e.get("rul") is not None else h["rul"]}


def n_diagnostic(e: Etat) -> Etat:
    return {"diag": outils.derive_shap(e["histo"]["fenetre"])}


def n_manuel(e: Etat) -> Etat:
    capteurs = [f["capteur"] for f in e.get("diag", {}).get("facteurs", [])]
    return {"sections": outils.manuel(capteurs, e.get("question", ""))}


def _priorite(rul):
    return "P1" if rul < 15 else "P2" if rul < 30 else "P3"


def n_redaction(e: Etat) -> Etat:
    rul, facteurs = e["rul"], e["diag"].get("facteurs", [])
    composant_ref = next((s["ref"] for s in e["sections"] if s["ref"] in COMPOSANTS), None)
    faits = {
        "moteur": e["unit"], "cycle": e["cycle"], "rul_predite": round(rul, 1), "priorite": _priorite(rul),
        "capteurs_qui_rapprochent_la_panne": facteurs,
        "evolution_capteurs_sur_30_cycles_pct": {f["capteur"]: e["histo"]["evolution_pct"].get(f["capteur"])
                                                 for f in facteurs},
    }
    extraits = "\n\n".join(s["texte"] for s in e["sections"])
    texte = appeler_llm([
        {"role": "system", "content": SYSTEME},
        {"role": "user", "content":
            f"FAITS :\n{json.dumps(faits, ensure_ascii=False, indent=1)}\n\nEXTRAITS DU MANUEL :\n{extraits}\n\n"
            "Rédige deux parties, sans rien d'autre :\nANALYSE: (3 phrases max : quel composant se dégrade "
            "et pourquoi, d'après les capteurs)\nACTIONS: (liste numérotée des étapes du manuel à appliquer, "
            "avec leur référence, et le délai imposé par la priorité)"}])
    m = re.search(r"ANALYSE\s*:?(.*?)ACTIONS\s*:?(.*)", texte or "", re.S | re.I)
    if m:
        analyse, actions, redige = m.group(1).strip(), m.group(2).strip(), f"agent IA ({HF_MODEL})"
    else:
        noms = ", ".join(f["nom"] for f in facteurs[:3]) or "non disponible"
        analyse = (f"RUL prédite de {rul:.0f} cycles (seuil rouge : 30). Les capteurs qui tirent le plus la "
                   f"prédiction vers la panne sont : {noms}. Composant suspecté : "
                   f"{COMPOSANTS.get(composant_ref, 'non disponible')}.")
        sec = next((s for s in e["sections"] if s["ref"] == composant_ref), None)
        etapes = re.findall(r"^\d\..*$", sec["texte"], re.M) if sec else []
        actions = "\n".join(etapes) or "Voir GEN-01."
        actions += f"\nDélai : priorité {_priorite(rul)} (voir GEN-01)."
        redige = "agent (modèle de texte, LLM non configuré)"
    ticket = outils.creer_ticket({
        "unit": e["unit"], "cycle": e["cycle"], "rul": round(rul, 1), "priorite": _priorite(rul),
        "composant": COMPOSANTS.get(composant_ref, "non déterminé"), "capteurs_en_cause": facteurs,
        "sections_manuel": [s["ref"] for s in e["sections"]], "analyse": analyse, "actions": actions,
        "redige_par": redige})
    return {"ticket": ticket}


def n_alerte(e: Etat) -> Etat:
    outils.alerter(e["ticket"])
    return {}


def n_contexte(e: Etat) -> Etat:
    if e.get("unit"):
        h = outils.historique(e["unit"])
        return {"histo": h, "rul": h["rul"], "cycle": h["cycle"], "diag": outils.derive_shap(h["fenetre"])}
    return {"histo": {"flotte": outils.resume_flotte()}, "diag": {}}


def n_reponse(e: Etat) -> Etat:
    h = dict(e["histo"])
    h.pop("fenetre", None)
    faits = {"donnees": h, "explication_modele": e.get("diag")}
    extraits = "\n\n".join(s["texte"] for s in e["sections"])
    rep = appeler_llm([
        {"role": "system", "content": SYSTEME},
        {"role": "user", "content": f"FAITS :\n{json.dumps(faits, ensure_ascii=False, default=str)}\n\n"
                                    f"EXTRAITS DU MANUEL :\n{extraits}\n\nQUESTION : {e['question']}"}])
    q = e["question"].lower()
    if rep is None and "flotte" in h and not re.search(r"critique|rouge|orange|flotte|moteur|état|etat|panne|rul", q):
        rep = ("Je suis l'agent de maintenance de la flotte turbofan. Je peux vous dire quels moteurs sont "
               "critiques, expliquer pourquoi un moteur est rouge (capteurs en cause) et indiquer la procédure "
               "du manuel. Exemples : « Quels moteurs sont critiques ? », « Pourquoi le moteur 31 est rouge ? ». "
               "(Mode sans LLM : configurez HF_TOKEN pour des réponses rédigées.)")
    if rep is None:
        if "flotte" in h:
            f = h["flotte"]
            rep = (f"Flotte : {len(f.get('vert', []))} vert, {len(f.get('orange', []))} orange, "
                   f"{len(f.get('rouge', []))} rouge. Moteurs rouges : "
                   f"{', '.join(f'{u} (RUL {r:.0f})' for u, r in f.get('rouge', [])) or 'aucun'}.")
        else:
            fac = ", ".join(f"{x['nom']} ({x['contribution_cycles']:+.1f})" for x in e["diag"].get("facteurs", []))
            rep = (f"Moteur {e['unit']} : RUL {h['rul']:.0f} cycles, statut {h['statut']}. "
                   f"Capteurs en cause : {fac or 'non disponible'}. "
                   f"Sections utiles : {', '.join(s['ref'] for s in e['sections'])}. (LLM non configuré)")
    return {"reponse": rep}


def construire():
    g = StateGraph(Etat)
    for nom, f in [("historique", n_historique), ("diagnostic", n_diagnostic), ("manuel", n_manuel),
                   ("redaction", n_redaction), ("alerte", n_alerte), ("contexte", n_contexte),
                   ("manuel_qa", n_manuel), ("reponse", n_reponse)]:
        g.add_node(nom, f)
    g.add_conditional_edges(START, lambda e: e["mode"], {"ticket": "historique", "question": "contexte"})
    for a, b in [("historique", "diagnostic"), ("diagnostic", "manuel"), ("manuel", "redaction"),
                 ("redaction", "alerte"), ("contexte", "manuel_qa"), ("manuel_qa", "reponse")]:
        g.add_edge(a, b)
    g.add_edge("alerte", END)
    g.add_edge("reponse", END)
    return g.compile()


AGENT = construire()


def handler(event, context):
    if event.get("question"):
        unit = event.get("unit")
        if not unit:
            m = re.search(r"moteur\s*(\d+)", event["question"], re.I)
            unit = int(m.group(1)) if m else None
        res = AGENT.invoke({"mode": "question", "question": event["question"], "unit": unit})
        return {"reponse": res["reponse"], "sections": [s["ref"] for s in res.get("sections", [])]}
    res = AGENT.invoke({"mode": "ticket", "unit": int(event["unit"]), "cycle": int(event.get("cycle", 0)),
                        "rul": float(event["rul"])})
    return {"ticket": res["ticket"]}
