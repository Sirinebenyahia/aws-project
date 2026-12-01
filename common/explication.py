"""Explication d'une prédiction XGBoost en Python pur (sans xgboost / numpy).

Méthode de Saabas (= xgboost `pred_contribs=True, approx_contribs=True`) : on suit le
chemin de chaque arbre ; à chaque nœud, la variation de la valeur moyenne attendue
est attribuée à la feature qui sert à découper. Somme des contributions + biais =
prédiction exacte. C'est l'approximation rapide de TreeSHAP.
"""
from common.features import CAPTEURS

NOMS_CAPTEURS = {
    "s2": "T24 - température sortie LPC", "s3": "T30 - température sortie HPC",
    "s4": "T50 - température sortie LPT", "s7": "P30 - pression sortie HPC",
    "s8": "Nf - vitesse fan", "s9": "Nc - vitesse core",
    "s11": "Ps30 - pression statique HPC", "s12": "phi - ratio débit carburant / Ps30",
    "s13": "NRf - vitesse fan corrigée", "s14": "NRc - vitesse core corrigée",
    "s15": "BPR - taux de dilution", "s17": "htBleed - enthalpie de prélèvement",
    "s20": "W31 - débit refroidissement HPT", "s21": "W32 - débit refroidissement LPT",
}


def _valeurs_attendues(noeud, out):
    """Valeur moyenne (pondérée par cover) de chaque nœud, récursivement."""
    if "leaf" in noeud:
        out[noeud["nodeid"]] = noeud["leaf"]
        return noeud["leaf"], noeud["cover"]
    total, poids = 0.0, 0.0
    for enfant in noeud["children"]:
        v, c = _valeurs_attendues(enfant, out)
        total, poids = total + v * c, poids + c
    out[noeud["nodeid"]] = total / poids
    return out[noeud["nodeid"]], poids


def contributions(modele, features):
    """modele : dict de arbres.json ; features : liste de 56 valeurs (ordre FEATURES).
    Renvoie (prediction, biais, {feature: contribution})."""
    x = dict(zip(modele["features"], features))
    contrib = {f: 0.0 for f in modele["features"]}
    biais = modele["base_score"]
    for arbre in modele["arbres"]:
        attendu = {}
        _valeurs_attendues(arbre, attendu)
        noeud = arbre
        biais += attendu[noeud["nodeid"]]
        while "leaf" not in noeud:
            suivant = noeud["yes"] if x[noeud["split"]] < noeud["split_condition"] else noeud["no"]
            enfant = next(e for e in noeud["children"] if e["nodeid"] == suivant)
            contrib[noeud["split"]] += attendu[enfant["nodeid"]] - attendu[noeud["nodeid"]]
            noeud = enfant
    return biais + sum(contrib.values()), biais, contrib


def par_capteur(contrib):
    """Regroupe les 4 features d'un capteur (mean/std/slope/last) -> contribution par capteur."""
    return {s: sum(v for f, v in contrib.items() if f.split("_")[0] == s) for s in CAPTEURS}


def top_facteurs(contrib, n=5):
    """Capteurs qui font le plus BAISSER la RUL (contribution négative = rapproche la panne)."""
    cap = par_capteur(contrib)
    return [(s, NOMS_CAPTEURS[s], round(v, 1)) for s, v in sorted(cap.items(), key=lambda kv: kv[1])[:n]]
