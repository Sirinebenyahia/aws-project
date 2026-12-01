"""Étape B : à exécuter depuis le PC (VS Code) ou un notebook SageMaker (Learner Lab, us-east-1).

Depuis le PC : copier les identifiants "AWS Details > AWS CLI" du Learner Lab dans
~/.aws/credentials (ils expirent à la fin de chaque session de 4 h).

Usage (depuis la racine du repo) :
    python sagemaker/lancer_sagemaker.py upload     # data/ -> S3
    python sagemaker/lancer_sagemaker.py train      # Training Job ml.m5.large
    python sagemaker/lancer_sagemaker.py deploy     # endpoint turbofan-rul (FACTURÉ À L'HEURE)
    python sagemaker/lancer_sagemaker.py test       # prédit la RUL d'un moteur de test
    python sagemaker/lancer_sagemaker.py delete     # SUPPRIME l'endpoint (fin de séance)
"""
import os
import sys

import boto3
import sagemaker
from sagemaker.serializers import CSVSerializer
from sagemaker.xgboost import XGBoost, XGBoostModel

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.features import DATASET, FENETRE, features_fenetre, lire_cmapss, statut  # noqa: E402

REGION = "us-east-1"
ENDPOINT = "turbofan-rul"
INSTANCE = "ml.m5.large"          # autorisé dans le Learner Lab
VERSION_XGB = "1.7-1"

session = sagemaker.Session(boto3.Session(region_name=REGION))
COMPTE = boto3.client("sts", region_name=REGION).get_caller_identity()["Account"]
try:
    ROLE = sagemaker.get_execution_role()      # dans un notebook SageMaker
except Exception:
    ROLE = f"arn:aws:iam::{COMPTE}:role/LabRole"   # depuis le PC (VS Code)
BUCKET = f"turbofan-pdm-{COMPTE}"              # nom de bucket unique
ICI = os.path.dirname(os.path.abspath(__file__))
RACINE = os.path.dirname(ICI)
FICHIER_JOB = os.path.join(ICI, ".dernier_job")


def upload():
    s3 = boto3.client("s3", region_name=REGION)
    try:
        s3.head_bucket(Bucket=BUCKET)
    except Exception:
        s3.create_bucket(Bucket=BUCKET)
    for f in (f"train_{DATASET}.txt", f"test_{DATASET}.txt", f"RUL_{DATASET}.txt"):
        dossier = "train" if f.startswith("train") else "test"
        s3.upload_file(os.path.join(RACINE, "data", f), BUCKET, f"raw/{dossier}/{f}")
        print(f"s3://{BUCKET}/raw/{dossier}/{f}")


def train():
    est = XGBoost(
        entry_point="train.py", source_dir=ICI, dependencies=[os.path.join(RACINE, "common")],
        framework_version=VERSION_XGB, role=ROLE, instance_count=1, instance_type=INSTANCE,
        output_path=f"s3://{BUCKET}/models/", base_job_name="turbofan-xgb",
        sagemaker_session=session, max_run=3600,
        # pas de metric_definitions : refusées par le conteneur XGBoost intégré.
        # Les métriques sont dans les logs et dans output/output.tar.gz (metriques.json).
    )
    est.fit({"train": f"s3://{BUCKET}/raw/train/", "test": f"s3://{BUCKET}/raw/test/"})
    open(FICHIER_JOB, "w").write(est.latest_training_job.name)
    print("Modèle :", est.model_data)


def _statut_endpoint():
    try:
        return boto3.client("sagemaker", region_name=REGION).describe_endpoint(
            EndpointName=ENDPOINT)["EndpointStatus"]
    except Exception:
        return None


def deploy():
    st = _statut_endpoint()
    if st in ("InService", "Creating", "Updating"):
        print(f"Endpoint {ENDPOINT} déjà présent ({st}) : rien à faire. PENSE À LE SUPPRIMER EN FIN DE SÉANCE.")
        return
    delete(silencieux=True)                  # restes d'une séance précédente (endpoint en échec, config)
    job = open(FICHIER_JOB).read().strip()
    model_data = session.describe_training_job(job)["ModelArtifacts"]["S3ModelArtifacts"]
    model = XGBoostModel(
        model_data=model_data, entry_point="train.py", source_dir=ICI,
        dependencies=[os.path.join(RACINE, "common")], framework_version=VERSION_XGB,
        role=ROLE, sagemaker_session=session,
    )
    model.deploy(initial_instance_count=1, instance_type=INSTANCE,
                 endpoint_name=ENDPOINT, serializer=CSVSerializer())
    print(f"Endpoint {ENDPOINT} en service. PENSE À LE SUPPRIMER EN FIN DE SÉANCE.")


def predire(features):
    rt = boto3.client("sagemaker-runtime", region_name=REGION)
    r = rt.invoke_endpoint(EndpointName=ENDPOINT, ContentType="text/csv",
                           Body=",".join(f"{x:.6f}" for x in features))
    return max(0.0, float(r["Body"].read().decode().strip().strip("[]").split(",")[0]))


def test(unit=1):
    import pandas as pd
    df = lire_cmapss(os.path.join(RACINE, "data", f"test_{DATASET}.txt"))
    vraie = pd.read_csv(os.path.join(RACINE, "data", f"RUL_{DATASET}.txt"), header=None)[0]
    g = df[df["unit"] == unit].sort_values("cycle").tail(FENETRE)
    rul = predire(features_fenetre(g.to_dict("records")))
    print(f"Moteur {unit} : RUL prédite = {rul:.1f} | vraie = {vraie[unit - 1]} | statut = {statut(rul)}")


def delete(silencieux=False):
    """Supprime l'endpoint puis sa configuration ; ignore ce qui n'existe déjà plus."""
    import time
    sm = boto3.client("sagemaker", region_name=REGION)
    supprime = False
    try:
        sm.delete_endpoint(EndpointName=ENDPOINT)
        supprime = True
        while _statut_endpoint() is not None:   # attendre la disparition avant de toucher la config
            time.sleep(5)
    except sm.exceptions.ClientError:
        pass
    try:
        sm.delete_endpoint_config(EndpointConfigName=ENDPOINT)
    except sm.exceptions.ClientError:
        pass
    if not silencieux:
        print(f"Endpoint {ENDPOINT} supprimé (le modèle reste sur S3)." if supprime
              else f"Aucun endpoint {ENDPOINT} en service (configuration nettoyée).")


if __name__ == "__main__":
    actions = {"upload": upload, "train": train, "deploy": deploy, "test": test, "delete": delete}
    if len(sys.argv) < 2 or sys.argv[1] not in actions:
        sys.exit(__doc__)
    if sys.argv[1] == "test" and len(sys.argv) > 2:
        test(int(sys.argv[2]))
    else:
        actions[sys.argv[1]]()
