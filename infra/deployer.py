"""Crée l'infrastructure des étapes C et D dans le Learner Lab (us-east-1, rôle LabRole).

À lancer depuis le notebook SageMaker, à la racine du repo :
    python infra/deployer.py tables                 # 3 tables DynamoDB
    python infra/deployer.py sns ton.email@exemple  # topic SNS + abonnement email (à confirmer)
    python infra/deployer.py lambda                 # crée / met à jour la Lambda turbofan-processor
    python infra/deployer.py test-lambda            # teste la Lambda sans Kafka (endpoint requis)
    python infra/deployer.py ec2                    # EC2 t3.small avec Docker + Kafka + le repo
    python infra/deployer.py status                 # état de toutes les briques
    python infra/deployer.py stop-ec2               # arrête l'EC2 (fin de séance)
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


def lambda_():
    lam = s.client("lambda")
    env = {"Variables": {"ENDPOINT": "turbofan-rul", "BUCKET": BUCKET, "SNS_TOPIC_ARN": topic_arn(),
                         "TABLE_WINDOW": "turbofan-engine-window",
                         "TABLE_STATE": "turbofan-engine-state"}}
    code = _zip_lambda()
    try:
        lam.get_function(FunctionName=FONCTION)
        lam.update_function_code(FunctionName=FONCTION, ZipFile=code)
        lam.get_waiter("function_updated_v2").wait(FunctionName=FONCTION)
        lam.update_function_configuration(FunctionName=FONCTION, Environment=env)
        print(f"{FONCTION} : mise à jour")
    except lam.exceptions.ResourceNotFoundException:
        lam.create_function(FunctionName=FONCTION, Runtime="python3.12", Role=ROLE_ARN,
                            Handler="handler.handler", Code={"ZipFile": code},
                            Timeout=60, MemorySize=256, Environment=env)
        print(f"{FONCTION} : créée")
    lam.get_waiter("function_active_v2").wait(FunctionName=FONCTION)
    lam.get_waiter("function_updated_v2").wait(FunctionName=FONCTION)
    print("Lambda prête.")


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
    else:
        sys.exit(__doc__)
