"""Pont Kafka -> Lambda (tourne sur l'EC2 Kafka, avec le rôle LabInstanceProfile).

Lit le topic engine-telemetry par paquets et appelle la Lambda turbofan-processor
de façon synchrone (l'ordre des cycles de chaque moteur est conservé).

    python3 producer/bridge.py            # laisser tourner, Ctrl+C pour arrêter
"""
import argparse
import json
import time

import boto3
from kafka import KafkaConsumer

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--bootstrap", default="localhost:9092")
    ap.add_argument("--fonction", default="turbofan-processor")
    ap.add_argument("--debut", action="store_true", help="relire le topic depuis le début")
    a = ap.parse_args()

    lam = boto3.client("lambda", region_name="us-east-1")
    cons = KafkaConsumer(
        "engine-telemetry",
        bootstrap_servers=a.bootstrap,
        group_id="turbofan-processor",
        auto_offset_reset="earliest" if a.debut else "latest",
        enable_auto_commit=False,
        value_deserializer=lambda v: json.loads(v.decode()),
    )
    print("En écoute sur engine-telemetry ... (Ctrl+C pour arrêter)")
    while True:
        paquets = cons.poll(timeout_ms=1000, max_records=200)
        records = [r.value for lot in paquets.values() for r in lot]
        if not records:
            continue
        rep = lam.invoke(FunctionName=a.fonction, Payload=json.dumps({"records": records}))
        res = json.loads(rep["Payload"].read())
        if rep.get("FunctionError"):
            print("ERREUR Lambda :", res.get("errorMessage", res))
            print("  -> nouvel essai dans 10 s (endpoint SageMaker déployé ?)")
            for tp, lot in paquets.items():   # on revient en arrière : rien n'est perdu
                cons.seek(tp, lot[0].offset)
            time.sleep(10)
            continue
        cons.commit()
        for p in res.get("predictions", []):
            print(f"moteur {p['unit']:>3} cycle {p['cycle']:>3}  RUL={p['rul']:6.1f}  {p['statut']}")
        for u in res.get("alertes", []):
            print(f"*** ALERTE : moteur {u} passe au ROUGE ***")
