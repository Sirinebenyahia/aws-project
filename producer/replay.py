"""Étape C : rejoue C-MAPSS FD001 dans Kafka, comme une flotte qui vole en temps réel.

Un message JSON par (moteur, cycle) ; clé Kafka = numéro du moteur (ordre garanti par moteur).
Tous les moteurs avancent ensemble : cycle 1 de chaque moteur, puis cycle 2, etc.

Exemples (sur l'EC2 Kafka) :
    python3 producer/replay.py                           # test_FD001, 1 cycle / seconde
    python3 producer/replay.py --speed 0.2 --units 24,31,34
    python3 producer/replay.py --fichier train --units 1,2,3   # va jusqu'à la panne -> rouge garanti
"""
import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone

from kafka import KafkaProducer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.features import COLONNES, DATASET  # noqa: E402

TOPIC = "engine-telemetry"


def lire(chemin):
    lignes = []
    with open(chemin) as f:
        for ligne in f:
            v = ligne.split()
            if not v:
                continue
            d = dict(zip(COLONNES, v))
            d["unit"], d["cycle"] = int(d["unit"]), int(d["cycle"])
            for k in COLONNES[2:]:
                d[k] = float(d[k])
            lignes.append(d)
    return sorted(lignes, key=lambda d: (d["cycle"], d["unit"]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fichier", choices=["test", "train"], default="test")
    ap.add_argument("--speed", type=float, default=1.0, help="secondes entre deux cycles")
    ap.add_argument("--units", default="", help="ex. 24,31,34 (vide = tous)")
    ap.add_argument("--bootstrap", default="localhost:9092")
    a = ap.parse_args()

    racine = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    lignes = lire(os.path.join(racine, "data", f"{a.fichier}_{DATASET}.txt"))
    if a.units:
        garder = {int(u) for u in a.units.split(",")}
        lignes = [l for l in lignes if l["unit"] in garder]

    prod = KafkaProducer(
        bootstrap_servers=a.bootstrap,
        key_serializer=lambda k: str(k).encode(),
        value_serializer=lambda v: json.dumps(v).encode(),
        acks="all",
    )
    cycle_courant, n = None, 0
    for msg in lignes:
        if cycle_courant is not None and msg["cycle"] != cycle_courant:
            prod.flush()
            print(f"cycle {cycle_courant} envoyé ({n} messages au total)")
            time.sleep(a.speed)
        cycle_courant = msg["cycle"]
        msg["ts"] = datetime.now(timezone.utc).isoformat()
        prod.send(TOPIC, key=msg["unit"], value=msg)
        n += 1
    prod.flush()
    print(f"Terminé : {n} messages envoyés sur {TOPIC}")
