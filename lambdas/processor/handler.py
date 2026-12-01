"""Étape D : Lambda turbofan-processor.

Entrée : {"records": [ {"unit": 12, "cycle": 87, "s2": ..., "ts": ...}, ... ]}
Pour chaque message :
  1. met à jour la fenêtre des 30 derniers cycles du moteur (DynamoDB turbofan-engine-window)
  2. dès 30 cycles : calcule les 56 features (common/features.py) et appelle l'endpoint SageMaker
  3. écrit l'état du moteur (DynamoDB turbofan-engine-state) : RUL + statut vert/orange/rouge
  4. archive brut + prédictions dans S3 (raw/telemetry/, processed/predictions/)
  5. au passage au ROUGE : alerte SNS (+ agent IA plus tard, variable AGENT_FUNCTION)
"""
import json
import os
import uuid
from datetime import datetime, timezone
from decimal import Decimal

import boto3

from common.features import CAPTEURS, FENETRE, features_fenetre, statut

ENDPOINT = os.environ.get("ENDPOINT", "turbofan-rul")
BUCKET = os.environ.get("BUCKET", "")
TABLE_WINDOW = os.environ.get("TABLE_WINDOW", "turbofan-engine-window")
TABLE_STATE = os.environ.get("TABLE_STATE", "turbofan-engine-state")
SNS_TOPIC_ARN = os.environ.get("SNS_TOPIC_ARN", "")
AGENT_FUNCTION = os.environ.get("AGENT_FUNCTION", "")

_ddb = boto3.resource("dynamodb")
_sm = boto3.client("sagemaker-runtime")
_s3 = boto3.client("s3")
_sns = boto3.client("sns")
_lambda = boto3.client("lambda")


def _dec(x):
    return Decimal(str(round(float(x), 2)))


def _predire(lignes_features):
    """Un seul appel à l'endpoint pour toutes les fenêtres complètes du paquet."""
    corps = "\n".join(",".join(f"{v:.6f}" for v in f) for f in lignes_features)
    rep = _sm.invoke_endpoint(EndpointName=ENDPOINT, ContentType="text/csv", Body=corps)
    texte = rep["Body"].read().decode().replace("[", "").replace("]", "")
    valeurs = [float(v) for v in texte.replace("\n", ",").split(",") if v.strip()]
    return [max(0.0, v) for v in valeurs]


def handler(event, context):
    records = event.get("records", [])
    if not records:
        return {"predictions": [], "alertes": []}
    t_win, t_state = _ddb.Table(TABLE_WINDOW), _ddb.Table(TABLE_STATE)

    par_moteur = {}
    for r in sorted(records, key=lambda r: (int(r["unit"]), int(r["cycle"]))):
        par_moteur.setdefault(int(r["unit"]), []).append(r)

    a_predire = []          # (unit, cycle, ts, features)
    nouvelles_fenetres = []
    for unit, msgs in par_moteur.items():
        item = t_win.get_item(Key={"unit": unit}).get("Item")
        fen = json.loads(item["fenetre"]) if item else []
        dernier = int(item["dernier_cycle"]) if item else 0
        for m in msgs:
            c = int(m["cycle"])
            if c == 1:                       # nouveau rejeu : on repart de zéro
                fen, dernier = [], 0
            if c <= dernier:                 # doublon (message relu) : ignoré
                continue
            fen = (fen + [{s: float(m[s]) for s in CAPTEURS}])[-FENETRE:]
            dernier = c
            if len(fen) == FENETRE:
                a_predire.append((unit, c, m.get("ts", ""), features_fenetre(fen)))
        nouvelles_fenetres.append({"unit": unit, "dernier_cycle": dernier, "fenetre": json.dumps(fen)})

    predictions, alertes = [], []
    # prédiction AVANT d'enregistrer les fenêtres : si l'endpoint échoue,
    # rien n'est enregistré et le paquet pourra être rejoué tel quel.
    ruls = _predire([f for *_, f in a_predire]) if a_predire else []
    for item in nouvelles_fenetres:
        t_win.put_item(Item=item)
    if a_predire:
        dernieres = {}
        for (unit, cycle, ts, _), rul in zip(a_predire, ruls):
            p = {"unit": unit, "cycle": cycle, "rul": round(rul, 1), "statut": statut(rul), "ts": ts}
            predictions.append(p)
            dernieres[unit] = p
        for unit, p in dernieres.items():
            ancien = t_state.get_item(Key={"unit": unit}).get("Item")
            ancien_statut = ancien["statut"] if ancien else None
            t_state.put_item(Item={
                "unit": unit, "cycle": p["cycle"], "rul": _dec(p["rul"]), "statut": p["statut"],
                "ts": p["ts"], "maj": datetime.now(timezone.utc).isoformat(),
            })
            if p["statut"] == "rouge" and ancien_statut != "rouge":
                alertes.append(unit)
                _alerter(p)

    _archiver(records, predictions)
    return {"predictions": predictions, "alertes": alertes}


def _alerter(p):
    if AGENT_FUNCTION:                       # étape E : l'agent rédige le ticket et envoie l'email
        _lambda.invoke(FunctionName=AGENT_FUNCTION, InvocationType="Event", Payload=json.dumps(p))
    elif SNS_TOPIC_ARN:                      # sans agent : alerte simple
        _sns.publish(
            TopicArn=SNS_TOPIC_ARN,
            Subject=f"[turbofan] Moteur {p['unit']} CRITIQUE (RUL {p['rul']:.0f} cycles)",
            Message=(f"Le moteur {p['unit']} est passé au statut ROUGE au cycle {p['cycle']}.\n"
                     f"RUL prédite : {p['rul']:.1f} cycles (seuil : 30).\n"
                     f"Une intervention de maintenance doit être planifiée."),
        )


def _archiver(records, predictions):
    if not BUCKET:
        return
    jour, nom = datetime.now(timezone.utc).strftime("%Y-%m-%d"), f"{uuid.uuid4().hex}.json"
    _s3.put_object(Bucket=BUCKET, Key=f"raw/telemetry/date={jour}/{nom}",
                   Body="\n".join(json.dumps(r) for r in records).encode())
    if predictions:
        _s3.put_object(Bucket=BUCKET, Key=f"processed/predictions/date={jour}/{nom}",
                       Body="\n".join(json.dumps(p) for p in predictions).encode())
