"""Étape E : agent IA (LangGraph) - Lambda turbofan-agent.

Deux modes :
  - ticket : {"unit": 31, "cycle": 196, "rul": 11.0, "statut": "rouge"}  (appelé par turbofan-processor)
      historique -> diagnostic (SHAP) -> manuel (RAG) -> rédaction (LLM) -> ticket + email
  - question : {"question": "Pourquoi le moteur 31 est rouge ?", "unit": 31}  (dashboard)
      contexte -> manuel (RAG) -> réponse (LLM)

LLM : Hugging Face ou Groq (API compatible OpenAI, Llama 3.1). Sans clé, ou si le LLM échoue,
l'agent rédige avec un modèle de texte : le pipeline ne s'arrête jamais.
"""
import json
import os
import re
import urllib.request
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

import outils

HF_TOKEN = os.environ.get("HF_TOKEN", "")   # clé du fournisseur LLM : hf_... (Hugging Face) ou gsk_... (Groq)
if HF_TOKEN.startswith("gsk_"):             # Groq : modèles open source (gpt-oss, Qwen), offre gratuite
    HF_URL = "https://api.groq.com/openai/v1/chat/completions"
    HF_MODEL = os.environ.get("HF_MODEL", "openai/gpt-oss-120b")
    _SECOURS = ["openai/gpt-oss-20b", "qwen/qwen3.8-27b", "llama-3.3-70b-versatile"]
else:                                       # Hugging Face Inference Providers
    HF_URL = "https://router.huggingface.co/v1/chat/completions"
    HF_MODEL = os.environ.get("HF_MODEL", "Qwen/Qwen2.5-7B-Instruct")
    _SECOURS = ["Qwen/Qwen2.5-7B-Instruct", "meta-llama/Llama-3.1-8B-Instruct", "openai/gpt-oss-20b"]

COMPOSANTS = {"HPC-01": "Compresseur haute pression (HPC)", "FAN-01": "Soufflante (Fan)",
              "LPC-01": "Compresseur basse pression (LPC)", "HPT-01": "Turbine haute pression (HPT)",
              "LPT-01": "Turbine basse pression (LPT)"}

SYSTEME = """Tu es un ingénieur de maintenance aéronautique. Règles strictes :
- Utilise UNIQUEMENT les faits fournis (mesures, explication du modèle, extraits du manuel).
- Ne cite que des références de sections et de tâches présentes dans les extraits du manuel.
- Si une information manque, écris "non disponible" au lieu de l'inventer.
- Réponds en français, de façon concise et factuelle."""

SYSTEME_CHAT = """Tu es l'agent IA de maintenance d'une flotte de moteurs turbofan (projet de maintenance
prédictive, données NASA C-MAPSS FD001). Un modèle XGBoost prédit la RUL (nombre de vols restants avant
panne) ; statuts : vert RUL > 60, orange 30-60, rouge < 30. Tu sais : lister les moteurs critiques, expliquer
pourquoi un moteur se dégrade (contribution des capteurs), donner la procédure du manuel, expliquer les
capteurs (s2 T24, s3 T30, s4 T50, s7 P30, s8 Nf, s9 Nc, s11 Ps30, s12 phi, s13 NRf, s14 NRc, s15 BPR,
s17 htBleed, s20 W31, s21 W32). Règles :
- Pour les moteurs, RUL, statuts et capteurs en cause : utilise UNIQUEMENT les FAITS fournis.
- Pour les procédures et références : utilise UNIQUEMENT les extraits du manuel ; n'invente aucune référence.
- Si on te salue ou te demande qui tu es, présente-toi et tes capacités en 2-3 phrases.
- Réponds en français, en Markdown, de façon concise (8 lignes max)."""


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


MODELES_SECOURS = _SECOURS
_modele_ok = {}


def appeler_llm(messages, max_tokens=500):
    """Essaie HF_MODEL puis des modèles de secours ; None si aucun LLM n'est disponible."""
    if not HF_TOKEN:
        return None
    candidats = [_modele_ok.get("nom")] if _modele_ok.get("nom") else []
    candidats += [m for m in [HF_MODEL] + MODELES_SECOURS if m not in candidats]
    for modele in candidats:
        corps = {"model": modele, "messages": messages, "max_tokens": max_tokens, "temperature": 0.2}
        if "gpt-oss" in modele:              # modèle à raisonnement : on limite la réflexion
            corps.update(reasoning_effort="low", max_tokens=max_tokens + 1500)
        req = urllib.request.Request(
            HF_URL, method="POST", data=json.dumps(corps).encode(),
            headers={"Authorization": f"Bearer {HF_TOKEN}", "Content-Type": "application/json",
                     "User-Agent": "turbofan-agent"})
        try:
            with urllib.request.urlopen(req, timeout=40) as r:
                texte = (json.loads(r.read())["choices"][0]["message"].get("content") or "").strip()
            if not texte:
                raise ValueError("réponse vide")
            _modele_ok["nom"] = modele
            return texte
        except Exception as ex:               # modèle indisponible : on essaie le suivant
            detail = ex.read().decode()[:200] if hasattr(ex, "read") else ""
            print(f"LLM {modele} indisponible : {ex} {detail}")
    return None


def nom_llm():
    return _modele_ok.get("nom", HF_MODEL)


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
    m = re.search(r"ANALYSE\W*(.*?)\W*ACTIONS\W*(.*)", texte or "", re.S | re.I)
    if m:
        def propre(t):
            return t.strip().strip("*#: \n").strip()
        analyse, actions, redige = propre(m.group(1)), propre(m.group(2)), f"agent IA ({nom_llm()})"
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
    diag = e.get("diag") or {}
    if "rul" in h and h.get("statut") != "inconnu":   # faits sans ambiguïté, priorité déjà calculée
        h["priorite_ticket"] = _priorite(h["rul"]) if h["rul"] < 30 else ("P3" if h["rul"] <= 60 else "aucune")
    faits = {"donnees": h,
             "capteurs_qui_rapprochent_la_panne": diag.get("facteurs", []),
             "rul_moyenne_de_la_flotte": diag.get("rul_moyenne_flotte")}
    extraits = "\n\n".join(s["texte"] for s in e["sections"])
    rep = appeler_llm([
        {"role": "system", "content": SYSTEME_CHAT},
        {"role": "user", "content": f"FAITS :\n{json.dumps(faits, ensure_ascii=False, default=str)}\n\n"
                                    f"EXTRAITS DU MANUEL :\n{extraits}\n\nQUESTION : {e['question']}"}])
    if rep is None:
        rep = reponse_sans_llm(e, h)
    return {"reponse": rep}


def _etapes(sections, ref_prefixes=("HPC", "FAN", "LPC", "HPT", "LPT")):
    sec = next((x for x in sections if x["ref"].split("-")[0] in ref_prefixes), None)
    if not sec:
        return None, []
    return sec["ref"], re.findall(r"^\d\..*$", sec["texte"], re.M)


def reponse_sans_llm(e, h):
    """Réponses par intention quand aucun LLM n'est configuré (aucune invention : que des faits)."""
    q = e["question"].lower()
    # 1) question sur un capteur
    m = re.search(r"\b(s\d{1,2})\b", q)
    if m and m.group(1) in outils.NOMS_CAPTEURS:
        c = m.group(1)
        secs = [x["ref"] for x in outils.manuel([c], "") if not x["ref"].startswith("GEN")]
        return f"**{c}** = {outils.NOMS_CAPTEURS[c]}. Sections du manuel qui l'utilisent : {', '.join(secs) or 'aucune'}."
    # 2) question sur un moteur précis
    if "flotte" not in h:
        if h.get("statut") == "inconnu":
            return f"Le moteur {e['unit']} n'est pas suivi pour l'instant (aucune donnée reçue)."
        fac = e["diag"].get("facteurs", [])
        ref, etapes = _etapes(e["sections"])
        lignes = [f"**Moteur {e['unit']}** : RUL prédite **{h['rul']:.0f} cycles** au cycle {h['cycle']}, "
                  f"statut **{h['statut'].upper()}**."]
        if fac:
            lignes.append("Capteurs qui rapprochent la panne (explication du modèle) :")
            lignes += [f"- {x['nom']} : {x['contribution_cycles']:+.1f} cycles" for x in fac[:4]]
        if h["statut"] == "vert":
            lignes.append("Aucune intervention nécessaire : surveillance normale (GEN-01).")
        elif ref:
            prio = "P1" if h["rul"] < 15 else "P2" if h["rul"] < 30 else "P3"
            lignes.append(f"Procédure **{ref}** (priorité {prio}) :")
            lignes += [f"  {x}" for x in etapes]
        return "\n".join(lignes)
    # 3) questions sur la flotte
    f = h["flotte"]
    rouges, oranges = f.get("rouge", []), f.get("orange", [])
    if re.search(r"critique|rouge|urgent|priorit|danger|panne|intervenir|orange|risque", q):
        if not rouges and not oranges:
            return "Aucun moteur critique : toute la flotte est au vert."
        lignes = [f"**{len(rouges)} moteur(s) rouge(s)** (intervention obligatoire, GEN-01) :"]
        lignes += [f"- moteur {u} : RUL {r:.0f} cycles ({'P1' if r < 15 else 'P2'})" for u, r in rouges]
        if oranges:
            lignes.append(f"**{len(oranges)} moteur(s) orange(s)** (inspection à planifier) :")
            lignes += [f"- moteur {u} : RUL {r:.0f} cycles" for u, r in oranges]
        lignes.append("Demandez « Pourquoi le moteur N est rouge ? » pour le détail.")
        return "\n".join(lignes)
    if re.search(r"flotte|combien|état|etat|résumé|resume|global|moteurs", q):
        total = sum(len(v) for v in f.values())
        return (f"Flotte de **{total} moteurs** : 🟢 {len(f.get('vert', []))} vert · 🟠 {len(oranges)} orange · "
                f"🔴 {len(rouges)} rouge. Le plus critique : "
                + (f"moteur {rouges[0][0]} (RUL {rouges[0][1]:.0f})." if rouges else "aucun."))
    return ("Je suis l'agent de maintenance de la flotte turbofan. Je peux :\n"
            "- lister les moteurs critiques : « Quels moteurs sont critiques ? »\n"
            "- expliquer un moteur : « Pourquoi le moteur 31 est rouge ? »\n"
            "- donner la procédure : « Que faire pour le moteur 1 ? »\n"
            "- expliquer un capteur : « C'est quoi s11 ? »\n"
            "_(Mode sans LLM : ajoutez un token Hugging Face pour des réponses rédigées librement.)_")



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
