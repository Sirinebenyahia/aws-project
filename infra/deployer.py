"""Crée l'infrastructure des étapes C et D dans le Learner Lab (us-east-1, rôle LabRole).

À lancer depuis le notebook SageMaker, à la racine du repo :
    python infra/deployer.py tables                 # 3 tables DynamoDB
    python infra/deployer.py sns ton.email@exemple  # topic SNS + abonnement email (à confirmer)
    python infra/deployer.py lambda                 # crée / met à jour la Lambda turbofan-processor
    python infra/deployer.py test-lambda            # teste la Lambda sans Kafka (endpoint requis)
    python infra/deployer.py ec2                    # EC2 t3.small avec Docker + Kafka + le repo
    python infra/deployer.py status                 # état de toutes les briques
    python infra/deployer.py stop-ec2               # arrête l'EC2 (fin de séance)
  Étape E (agent IA) :
    python infra/deployer.py agent [hf_token]       # Lambda turbofan-agent (LangGraph), reliée au processor
    python infra/deployer.py test-agent 31          # rédige un ticket pour le moteur 31 + email
    python infra/deployer.py ask "Quels moteurs sont critiques ?"
  Étape F :
    python infra/deployer.py rapport                # Lambda + règle EventBridge 8 h
    python infra/deployer.py test-rapport           # envoie le rapport tout de suite
    python infra/deployer.py glue                   # Glue crawler + base Athena 'turbofan'
    python infra/deployer.py dashboard              # ouvre le port 8501 de l'EC2, affiche l'URL
"""
import io
import json
import os
import sys
import time
import zipfile

import boto3

REGION = "us-east-1"
RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RACINE)
from common.features import COLONNES, DATASET  # noqa: E402

REPO = "https://github.com/Sirinebenyahia/aws-project.git"
FONCTION = "turbofan-processor"
TOPIC = "turbofan-alerts"
TABLES = {
    "turbofan-engine-window": ("unit", "N"),
    "turbofan-engine-state": ("unit", "N"),
    "turbofan-tickets": ("ticket_id", "S"),
}
NOM_EC2 = "turbofan-kafka"

s = boto3.Session(region_name=REGION)
COMPTE = s.client("sts").get_caller_identity()["Account"]
ROLE_ARN = f"arn:aws:iam::{COMPTE}:role/LabRole"
BUCKET = f"turbofan-pdm-{COMPTE}"


def tables():
    ddb = s.client("dynamodb")
    existantes = ddb.list_tables()["TableNames"]
    for nom, (cle, typ) in TABLES.items():
        if nom in existantes:
            print(f"{nom} : existe déjà")
            continue
        ddb.create_table(TableName=nom, BillingMode="PAY_PER_REQUEST",
                         AttributeDefinitions=[{"AttributeName": cle, "AttributeType": typ}],
                         KeySchema=[{"AttributeName": cle, "KeyType": "HASH"}])
        print(f"{nom} : créée")
    for nom in TABLES:
        ddb.get_waiter("table_exists").wait(TableName=nom)
    print("Tables prêtes.")


def topic_arn():
    return s.client("sns").create_topic(Name=TOPIC)["TopicArn"]   # idempotent


def sns(email):
    arn = topic_arn()
    s.client("sns").subscribe(TopicArn=arn, Protocol="email", Endpoint=email)
    print(f"Topic {arn}\nUn email de confirmation a été envoyé à {email} : clique sur 'Confirm subscription'.")


def _zip_lambda():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(os.path.join(RACINE, "lambdas", "processor", "handler.py"), "handler.py")
        z.write(os.path.join(RACINE, "common", "__init__.py"), "common/__init__.py")
        z.write(os.path.join(RACINE, "common", "features.py"), "common/features.py")
    return buf.getvalue()


def _existe(nom):
    try:
        s.client("lambda").get_function(FunctionName=nom)
        return True
    except Exception:
        return False


def _deployer_lambda(nom, handler, env, zip_bytes=None, s3_key=None, timeout=60, memoire=256):
    lam = s.client("lambda")
    code = {"ZipFile": zip_bytes} if zip_bytes else {"S3Bucket": BUCKET, "S3Key": s3_key}
    if _existe(nom):
        lam.update_function_code(FunctionName=nom, **code)
        lam.get_waiter("function_updated_v2").wait(FunctionName=nom)
        lam.update_function_configuration(FunctionName=nom, Environment={"Variables": env},
                                          Timeout=timeout, MemorySize=memoire, Handler=handler)
        print(f"{nom} : mise à jour")
    else:
        lam.create_function(FunctionName=nom, Runtime="python3.12", Role=ROLE_ARN, Handler=handler,
                            Code=code, Timeout=timeout, MemorySize=memoire, Environment={"Variables": env})
        print(f"{nom} : créée")
    lam.get_waiter("function_active_v2").wait(FunctionName=nom)
    lam.get_waiter("function_updated_v2").wait(FunctionName=nom)


def lambda_():
    env = {"ENDPOINT": "turbofan-rul", "BUCKET": BUCKET, "SNS_TOPIC_ARN": topic_arn(),
           "TABLE_WINDOW": "turbofan-engine-window", "TABLE_STATE": "turbofan-engine-state"}
    if _existe(AGENT):                       # l'agent rédige les tickets et envoie les emails
        env["AGENT_FUNCTION"] = AGENT
    _deployer_lambda(FONCTION, "handler.handler", env, zip_bytes=_zip_lambda())
    print("Lambda prête." + (" (reliée à l'agent IA)" if "AGENT_FUNCTION" in env else ""))


# ------------------------------------------------------------------ étape E : agent
AGENT = "turbofan-agent"


def _arbres_vers_s3():
    """Copie arbres.json (exporté par train.py) du dernier Training Job vers s3://BUCKET/models/."""
    import tarfile
    sm = s.client("sagemaker")
    jobs = sm.list_training_jobs(NameContains="turbofan-xgb", StatusEquals="Completed",
                                 SortBy="CreationTime", SortOrder="Descending")["TrainingJobSummaries"]
    if not jobs:
        sys.exit("Aucun Training Job terminé : lance d'abord python sagemaker/lancer_sagemaker.py train")
    art = sm.describe_training_job(TrainingJobName=jobs[0]["TrainingJobName"])["ModelArtifacts"]["S3ModelArtifacts"]
    b, k = art.replace("s3://", "").split("/", 1)
    tar = io.BytesIO(s.client("s3").get_object(Bucket=b, Key=k)["Body"].read())
    with tarfile.open(fileobj=tar) as t:
        if "arbres.json" not in t.getnames():
            sys.exit("Ce modèle n'a pas arbres.json : relance l'entraînement (git pull puis "
                     "lancer_sagemaker.py delete / train / deploy).")
        s.client("s3").put_object(Bucket=BUCKET, Key="models/arbres.json", Body=t.extractfile("arbres.json").read())
    print(f"Explication du modèle : arbres.json copié depuis {jobs[0]['TrainingJobName']}")


def agent(hf_token=""):
    import shutil
    import subprocess
    import tempfile
    _arbres_vers_s3()
    build = tempfile.mkdtemp()
    print("Installation de LangGraph pour Lambda (Python 3.12, Linux)...")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "langgraph", "--target", build,
                    "--platform", "manylinux2014_x86_64", "--implementation", "cp",
                    "--python-version", "3.12", "--only-binary=:all:"], check=True)
    for src, dst in [("agent/graphe.py", "graphe.py"), ("agent/outils.py", "outils.py"),
                     ("rag/manual/manuel.md", "manuel.md"), ("common/__init__.py", "common/__init__.py"),
                     ("common/features.py", "common/features.py"),
                     ("common/explication.py", "common/explication.py")]:
        os.makedirs(os.path.dirname(os.path.join(build, dst)) or build, exist_ok=True)
        shutil.copy(os.path.join(RACINE, src), os.path.join(build, dst))
    archive = shutil.make_archive(os.path.join(tempfile.gettempdir(), "turbofan-agent"), "zip", build)
    s.client("s3").upload_file(archive, BUCKET, "code/turbofan-agent.zip")
    env = {"BUCKET": BUCKET, "SNS_TOPIC_ARN": topic_arn()}
    if hf_token:
        env["HF_TOKEN"] = hf_token
    elif _existe(AGENT):                     # garder le token déjà configuré
        ancien = s.client("lambda").get_function_configuration(FunctionName=AGENT)
        if "HF_TOKEN" in ancien.get("Environment", {}).get("Variables", {}):
            env["HF_TOKEN"] = ancien["Environment"]["Variables"]["HF_TOKEN"]
    _deployer_lambda(AGENT, "graphe.handler", env, s3_key="code/turbofan-agent.zip", timeout=120, memoire=512)
    fournisseur = "Groq (gpt-oss-120b, open source)" if env.get("HF_TOKEN", "").startswith("gsk_") else "Hugging Face"
    print("Agent prêt" + (f" avec LLM {fournisseur}." if "HF_TOKEN" in env else " (sans LLM : tickets rédigés par modèle de texte)."))
    lambda_()                                # relie le processor à l'agent


def test_agent(unit=31):
    etat = s.resource("dynamodb").Table("turbofan-engine-state").get_item(Key={"unit": unit}).get("Item")
    if not etat:
        sys.exit(f"Moteur {unit} inconnu : lance d'abord python infra/deployer.py test-lambda {unit}")
    rep = s.client("lambda").invoke(FunctionName=AGENT, Payload=json.dumps(
        {"unit": unit, "cycle": int(etat["cycle"]), "rul": float(etat["rul"])}))
    res = json.loads(rep["Payload"].read())
    print(json.dumps(res, indent=2, ensure_ascii=False, default=str))


def demander(question):
    rep = s.client("lambda").invoke(FunctionName=AGENT, Payload=json.dumps({"question": question}))
    print(json.loads(rep["Payload"].read()).get("reponse"))


# ------------------------------------------------------------------ étape F : rapport 8 h
RAPPORT = "turbofan-daily-report"


def rapport():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.write(os.path.join(RACINE, "lambdas", "rapport", "handler.py"), "handler.py")
    _deployer_lambda(RAPPORT, "handler.handler", {"SNS_TOPIC_ARN": topic_arn()}, zip_bytes=buf.getvalue())
    ev, lam = s.client("events"), s.client("lambda")
    # 8 h à Tunis (UTC+1) = 7 h UTC
    regle = ev.put_rule(Name="turbofan-rapport-8h", ScheduleExpression="cron(0 7 * * ? *)", State="ENABLED",
                        Description="Rapport quotidien de la flotte turbofan à 8 h (heure de Tunis)")
    arn = lam.get_function(FunctionName=RAPPORT)["Configuration"]["FunctionArn"]
    ev.put_targets(Rule="turbofan-rapport-8h", Targets=[{"Id": "rapport", "Arn": arn}])
    try:
        lam.add_permission(FunctionName=RAPPORT, StatementId="eventbridge-8h", Action="lambda:InvokeFunction",
                           Principal="events.amazonaws.com", SourceArn=regle["RuleArn"])
    except lam.exceptions.ResourceConflictException:
        pass
    print("Règle EventBridge turbofan-rapport-8h : tous les jours à 8 h (Tunis).")


def test_rapport():
    rep = s.client("lambda").invoke(FunctionName=RAPPORT, Payload=b"{}")
    print(json.loads(rep["Payload"].read()).get("rapport"))


# ------------------------------------------------------------------ Glue + Athena
def glue():
    g = s.client("glue")
    try:
        g.create_database(DatabaseInput={"Name": "turbofan"})
    except g.exceptions.AlreadyExistsException:
        pass
    try:
        g.create_crawler(Name="turbofan-predictions", Role=ROLE_ARN, DatabaseName="turbofan",
                         Targets={"S3Targets": [{"Path": f"s3://{BUCKET}/processed/predictions/"},
                                                {"Path": f"s3://{BUCKET}/raw/telemetry/"}]})
    except g.exceptions.AlreadyExistsException:
        pass
    g.start_crawler(Name="turbofan-predictions")
    print("Crawler lancé (~1 min). Ensuite, dans Athena (résultats : "
          f"s3://{BUCKET}/athena/), base 'turbofan' :\n"
          "  SELECT unit, min(rul) AS rul_min, max(cycle) AS dernier_cycle FROM predictions GROUP BY unit ORDER BY rul_min;")


# ------------------------------------------------------------------ dashboard
def dashboard():
    ec2 = s.client("ec2")
    sg = ec2.describe_security_groups(Filters=[{"Name": "group-name", "Values": ["turbofan-kafka-sg"]}])[
        "SecurityGroups"][0]["GroupId"]
    try:
        ec2.authorize_security_group_ingress(GroupId=sg, IpPermissions=[{
            "IpProtocol": "tcp", "FromPort": 8501, "ToPort": 8501, "IpRanges": [{"CidrIp": "0.0.0.0/0"}]}])
    except ec2.exceptions.ClientError:
        pass
    i = _instance()
    ip = i.get("PublicIpAddress") if i else None
    print(f"Port 8501 ouvert. Dashboard : http://{ip}:8501" if ip else "EC2 éteinte : python infra/deployer.py ec2")


def test_lambda(unit=24):
    """Envoie les 35 derniers cycles d'un moteur de test directement à la Lambda."""
    lignes = []
    with open(os.path.join(RACINE, "data", f"test_{DATASET}.txt")) as f:
        for l in f:
            d = dict(zip(COLONNES, l.split()))
            if d and int(d["unit"]) == unit:
                lignes.append({k: (int(v) if k in ("unit", "cycle") else float(v)) for k, v in d.items()})
    lignes = lignes[-35:]
    rep = s.client("lambda").invoke(FunctionName=FONCTION, Payload=json.dumps({"records": lignes}))
    res = json.loads(rep["Payload"].read())
    if rep.get("FunctionError"):
        print("ERREUR :", json.dumps(res, indent=2))
        return
    for p in res["predictions"][-3:]:
        print(p)
    print("Alertes :", res["alertes"])


USER_DATA = f"""#!/bin/bash
set -x
dnf install -y docker git python3-pip
systemctl enable --now docker
docker run -d --name kafka --restart unless-stopped -p 9092:9092 apache/kafka:3.8.0
for i in $(seq 1 30); do
  docker exec kafka /opt/kafka/bin/kafka-topics.sh --bootstrap-server localhost:9092 \\
    --create --if-not-exists --topic engine-telemetry --partitions 3 --replication-factor 1 && break
  sleep 5
done
cd /home/ec2-user
git clone {REPO} aws-project
cd aws-project && mkdir -p data && cd data
curl -s -o nasa.zip "https://phm-datasets.s3.amazonaws.com/NASA/6.+Turbofan+Engine+Degradation+Simulation+Data+Set.zip"
python3 -c "import zipfile,io,glob
z=zipfile.ZipFile('nasa.zip')
for n in z.namelist():
    if n.endswith('.zip'):
        zipfile.ZipFile(io.BytesIO(z.read(n))).extractall('.')"
find . -name '*FD001.txt' -exec mv {{}} . \\; 2>/dev/null
rm -f nasa.zip
pip3 install kafka-python boto3
chown -R ec2-user:ec2-user /home/ec2-user/aws-project
echo "TURBOFAN PRET" > /home/ec2-user/PRET.txt
"""


def _instance():
    ec2 = s.client("ec2")
    r = ec2.describe_instances(Filters=[
        {"Name": "tag:Name", "Values": [NOM_EC2]},
        {"Name": "instance-state-name", "Values": ["pending", "running", "stopping", "stopped"]}])
    inst = [i for res in r["Reservations"] for i in res["Instances"]]
    return inst[0] if inst else None


def ec2_():
    ec2 = s.client("ec2")
    i = _instance()
    if i:
        if i["State"]["Name"] == "stopped":
            ec2.start_instances(InstanceIds=[i["InstanceId"]])
            print(f"{NOM_EC2} ({i['InstanceId']}) : redémarrage")
        else:
            print(f"{NOM_EC2} ({i['InstanceId']}) : déjà {i['State']['Name']}")
        return
    vpc = ec2.describe_vpcs(Filters=[{"Name": "isDefault", "Values": ["true"]}])["Vpcs"][0]["VpcId"]
    try:
        sg = ec2.create_security_group(GroupName="turbofan-kafka-sg", VpcId=vpc,
                                       Description="SSH (EC2 Instance Connect) pour turbofan-kafka")["GroupId"]
        ec2.authorize_security_group_ingress(GroupId=sg, IpPermissions=[{
            "IpProtocol": "tcp", "FromPort": 22, "ToPort": 22, "IpRanges": [{"CidrIp": "0.0.0.0/0"}]}])
    except ec2.exceptions.ClientError:
        sg = ec2.describe_security_groups(Filters=[{"Name": "group-name", "Values": ["turbofan-kafka-sg"]}])[
            "SecurityGroups"][0]["GroupId"]
    ami = s.client("ssm").get_parameter(
        Name="/aws/service/ami-amazon-linux-latest/al2023-ami-kernel-default-x86_64")["Parameter"]["Value"]
    r = ec2.run_instances(
        ImageId=ami, InstanceType="t3.small", MinCount=1, MaxCount=1,
        IamInstanceProfile={"Name": "LabInstanceProfile"}, SecurityGroupIds=[sg], UserData=USER_DATA,
        BlockDeviceMappings=[{"DeviceName": "/dev/xvda", "Ebs": {"VolumeSize": 20, "VolumeType": "gp3"}}],
        TagSpecifications=[{"ResourceType": "instance", "Tags": [{"Key": "Name", "Value": NOM_EC2}]}])
    print(f"{NOM_EC2} ({r['Instances'][0]['InstanceId']}) : créée. Installation de Kafka ~5 min.")


def stop_ec2():
    i = _instance()
    if i and i["State"]["Name"] in ("pending", "running"):
        s.client("ec2").stop_instances(InstanceIds=[i["InstanceId"]])
        print(f"{NOM_EC2} : arrêt en cours")
    else:
        print(f"{NOM_EC2} : rien à arrêter")


def status():
    ddb = s.client("dynamodb").list_tables()["TableNames"]
    for t in TABLES:
        print(f"DynamoDB {t:<25} {'OK' if t in ddb else 'absente'}")
    try:
        s.client("lambda").get_function(FunctionName=FONCTION)
        print(f"Lambda   {FONCTION:<25} OK")
    except Exception:
        print(f"Lambda   {FONCTION:<25} absente")
    try:
        st = s.client("sagemaker").describe_endpoint(EndpointName="turbofan-rul")["EndpointStatus"]
    except Exception:
        st = "absent (python sagemaker/lancer_sagemaker.py deploy)"
    print(f"Endpoint turbofan-rul             {st}")
    i = _instance()
    print(f"EC2      {NOM_EC2:<25} {i['State']['Name'] if i else 'absente'}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "tables":
        tables()
    elif cmd == "sns" and len(sys.argv) > 2:
        sns(sys.argv[2])
    elif cmd == "lambda":
        lambda_()
    elif cmd == "test-lambda":
        test_lambda(int(sys.argv[2]) if len(sys.argv) > 2 else 24)
    elif cmd == "ec2":
        ec2_()
    elif cmd == "stop-ec2":
        stop_ec2()
    elif cmd == "status":
        status()
    elif cmd == "agent":
        agent(sys.argv[2] if len(sys.argv) > 2 else "")
    elif cmd == "test-agent":
        test_agent(int(sys.argv[2]) if len(sys.argv) > 2 else 31)
    elif cmd == "ask" and len(sys.argv) > 2:
        demander(" ".join(sys.argv[2:]))
    elif cmd == "rapport":
        rapport()
    elif cmd == "test-rapport":
        test_rapport()
    elif cmd == "glue":
        glue()
    elif cmd == "dashboard":
        dashboard()
    else:
        sys.exit(__doc__)
