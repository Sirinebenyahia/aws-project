"""Étape F : Lambda turbofan-daily-report, déclenchée chaque matin par EventBridge.

Envoie par email (SNS) l'état de la flotte et les tickets ouverts.
"""
import os
from datetime import datetime, timezone

import boto3

SNS_TOPIC_ARN = os.environ.get("SNS_TOPIC_ARN", "")
ddb = boto3.resource("dynamodb")


def handler(event, context):
    etats = ddb.Table("turbofan-engine-state").scan().get("Items", [])
    tk = [t for t in ddb.Table("turbofan-tickets").scan().get("Items", []) if t.get("etat") == "ouvert"]
    par = {"vert": [], "orange": [], "rouge": []}
    for e in etats:
        par.setdefault(e["statut"], []).append(e)
    lignes = [f"Rapport quotidien de la flotte - {datetime.now(timezone.utc):%d/%m/%Y}", "",
              f"Moteurs suivis : {len(etats)}",
              f"  vert   : {len(par['vert'])}", f"  orange : {len(par['orange'])}",
              f"  rouge  : {len(par['rouge'])}", ""]
    for stt in ("rouge", "orange"):
        if par[stt]:
            lignes.append(f"Moteurs {stt.upper()} :")
            for e in sorted(par[stt], key=lambda e: float(e["rul"])):
                lignes.append(f"  - moteur {int(e['unit'])} : RUL {float(e['rul']):.0f} cycles (cycle {int(e['cycle'])})")
            lignes.append("")
    lignes.append(f"Tickets ouverts : {len(tk)}")
    for t in sorted(tk, key=lambda t: t["priorite"]):
        lignes.append(f"  - {t['ticket_id']} {t['priorite']} moteur {int(t['unit'])} : {t['composant']}")
    corps = "\n".join(lignes)
    if SNS_TOPIC_ARN:
        boto3.client("sns").publish(TopicArn=SNS_TOPIC_ARN, Subject="[turbofan] Rapport quotidien de la flotte",
                                    Message=corps)
    return {"rapport": corps}
