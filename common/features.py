"""Calcul des features partagé entre l'entraînement (SageMaker) et la Lambda.

Dataset : FD001 (1 condition de vol, panne HPC).
Pour chaque capteur, sur les 30 derniers cycles : moyenne, écart-type (ddof=1),
pente (droite des moindres carrés), dernière valeur -> 14 x 4 = 56 features.

`features_fenetre` est en Python pur (pas de numpy/pandas) pour tourner dans une
Lambda sans layer. `creer_features` (pandas) sert à l'entraînement et donne
exactement les mêmes valeurs.
"""
import math

DATASET = "FD001"
COLONNES = ["unit", "cycle", "op1", "op2", "op3"] + [f"s{i}" for i in range(1, 22)]
CAPTEURS = ["s2", "s3", "s4", "s7", "s8", "s9", "s11", "s12",
            "s13", "s14", "s15", "s17", "s20", "s21"]
FENETRE = 30
RUL_MAX = 125
FEATURES = [f"{s}_{k}" for s in CAPTEURS for k in ("mean", "std", "slope", "last")]

_T = [i - (FENETRE - 1) / 2 for i in range(FENETRE)]     # -14.5 ... +14.5
_T_DENOM = sum(t * t for t in _T)


def statut(rul):
    """vert (> 60), orange (30-60), rouge (< 30)."""
    if rul < 30:
        return "rouge"
    if rul <= 60:
        return "orange"
    return "vert"


def features_fenetre(lignes):
    """lignes : liste de dicts {"s2": ..., ...} des 30 derniers cycles, du plus ancien au plus récent.
    Renvoie la liste des 56 features dans l'ordre de FEATURES."""
    if len(lignes) != FENETRE:
        raise ValueError(f"il faut exactement {FENETRE} cycles, reçu {len(lignes)}")
    out = []
    for s in CAPTEURS:
        v = [float(l[s]) for l in lignes]
        m = sum(v) / FENETRE
        std = math.sqrt(sum((x - m) ** 2 for x in v) / (FENETRE - 1))
        slope = sum(t * x for t, x in zip(_T, v)) / _T_DENOM
        out += [m, std, slope, v[-1]]
    return out


def lire_cmapss(chemin):
    import pandas as pd
    return pd.read_csv(chemin, sep=r"\s+", header=None, names=COLONNES)


def ajouter_rul(df):
    df = df.copy()
    df["RUL"] = (df.groupby("unit")["cycle"].transform("max") - df["cycle"]).clip(upper=RUL_MAX)
    return df


def creer_features(df):
    """Version pandas (entraînement) : une ligne par (moteur, cycle) dès le 30e cycle."""
    import numpy as np
    import pandas as pd
    t = np.array(_T)
    res = []
    for _, g in df.groupby("unit"):
        g = g.sort_values("cycle")
        f = pd.DataFrame({"unit": g["unit"].values, "cycle": g["cycle"].values})
        for s in CAPTEURS:
            fen = g[s].rolling(FENETRE)
            f[f"{s}_mean"] = fen.mean().values
            f[f"{s}_std"] = fen.std().values
            f[f"{s}_slope"] = fen.apply(lambda v: np.dot(t, v) / _T_DENOM, raw=True).values
            f[f"{s}_last"] = g[s].values
        if "RUL" in g:
            f["RUL"] = g["RUL"].values
        res.append(f)
    return pd.concat(res).dropna().reset_index(drop=True)
