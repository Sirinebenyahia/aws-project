"""Étape F : dashboard Streamlit de la flotte.

Lancer (sur l'EC2 turbofan-kafka, ou sur un PC avec les identifiants du Learner Lab) :
    python3 -m streamlit run dashboard/app.py --server.port 8501
"""
import json
from datetime import datetime, timezone

import boto3
import pandas as pd
import streamlit as st

REGION = "us-east-1"
s = boto3.Session(region_name=REGION)
COMPTE = s.client("sts").get_caller_identity()["Account"]
BUCKET = f"turbofan-pdm-{COMPTE}"
ddb = s.resource("dynamodb")
COULEURS = {"vert": "#2e7d32", "orange": "#ef6c00", "rouge": "#c62828"}

st.set_page_config(page_title="Turbofan - maintenance prédictive", page_icon="✈️", layout="wide")


@st.cache_data(ttl=5)
def etat_flotte():
    items = ddb.Table("turbofan-engine-state").scan().get("Items", [])
    df = pd.DataFrame(items)
    if df.empty:
        return df
    df["unit"], df["cycle"], df["rul"] = df["unit"].astype(int), df["cycle"].astype(int), df["rul"].astype(float)
    return df.sort_values("rul")


@st.cache_data(ttl=10)
def tickets():
    items = ddb.Table("turbofan-tickets").scan().get("Items", [])
    return sorted(items, key=lambda t: t.get("cree_le", ""), reverse=True)


@st.cache_data(ttl=15)
def historique(unit):
    """Prédictions du moteur, relues depuis S3 processed/predictions/ (jour courant)."""
    s3 = s.client("s3")
    jour = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    lignes = []
    for page in s3.get_paginator("list_objects_v2").paginate(
            Bucket=BUCKET, Prefix=f"processed/predictions/date={jour}/"):
        for obj in page.get("Contents", []):
            corps = s3.get_object(Bucket=BUCKET, Key=obj["Key"])["Body"].read().decode()
            lignes += [p for p in map(json.loads, corps.splitlines()) if p["unit"] == unit]
    df = pd.DataFrame(lignes)
    return df.sort_values("cycle").drop_duplicates("cycle", keep="last") if not df.empty else df


def demander_agent(question, unit=None):
    rep = s.client("lambda").invoke(FunctionName="turbofan-agent",
                                    Payload=json.dumps({"question": question, "unit": unit}))
    res = json.loads(rep["Payload"].read())
    return res.get("reponse") or f"Erreur de l'agent : {res}"


st.title("✈️ Maintenance prédictive : flotte turbofan (FD001)")
vue = st.sidebar.radio("Vue", ["Flotte", "Moteur", "Tickets", "Chat avec l'agent"])
if st.sidebar.button("Rafraîchir"):
    st.cache_data.clear()
st.sidebar.caption("Statuts : vert RUL > 60 · orange 30–60 · rouge < 30")

df = etat_flotte()

if vue == "Flotte":
    if df.empty:
        st.info("Aucun moteur pour l'instant : lancez producer/replay.py.")
    else:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Moteurs suivis", len(df))
        for col, stt in zip((c2, c3, c4), ("vert", "orange", "rouge")):
            col.metric(stt.capitalize(), int((df["statut"] == stt).sum()))
        st.subheader("RUL prédite par moteur")
        st.bar_chart(df.set_index("unit")["rul"].sort_index())
        st.subheader("Détail")
        pastille = {"vert": "🟢 vert", "orange": "🟠 orange", "rouge": "🔴 rouge"}
        tab = df[["unit", "cycle", "rul", "statut", "maj"]].copy()
        tab["statut"] = tab["statut"].map(lambda v: pastille.get(v, v))
        st.dataframe(tab.rename(columns={"unit": "Moteur", "cycle": "Cycle", "rul": "RUL (cycles)",
                                         "statut": "Statut", "maj": "Mise à jour"}),
                     hide_index=True, use_container_width=True)

elif vue == "Moteur":
    if df.empty:
        st.info("Aucun moteur pour l'instant.")
    else:
        unit = st.selectbox("Moteur", sorted(df["unit"]))
        ligne = df[df["unit"] == unit].iloc[0]
        c1, c2, c3 = st.columns(3)
        c1.metric("RUL prédite", f"{ligne['rul']:.0f} cycles")
        c2.metric("Cycle", int(ligne["cycle"]))
        c3.markdown(f"### <span style='color:{COULEURS[ligne['statut']]}'>● {ligne['statut'].upper()}</span>",
                    unsafe_allow_html=True)
        h = historique(int(unit))
        if not h.empty:
            h = h.set_index("cycle")[["rul"]]
            h["seuil rouge (30)"], h["seuil orange (60)"] = 30, 60
            st.line_chart(h)
        tk = [t for t in tickets() if int(t["unit"]) == int(unit)]
        if tk:
            st.subheader(f"Dernier ticket : {tk[0]['ticket_id']} ({tk[0]['priorite']})")
            st.write(tk[0]["analyse"])
        if st.button("Expliquer ce moteur (agent IA)"):
            with st.spinner("L'agent analyse les capteurs et le manuel..."):
                st.write(demander_agent(f"Pourquoi le moteur {unit} a-t-il cette RUL et que faut-il faire ?",
                                        int(unit)))

elif vue == "Tickets":
    tk = tickets()
    if not tk:
        st.info("Aucun ticket : un ticket est créé automatiquement quand un moteur passe au rouge.")
    for t in tk:
        with st.expander(f"{t['ticket_id']} · {t['priorite']} · Moteur {t['unit']} · {t['composant']} · "
                         f"RUL {float(t['rul']):.0f}"):
            st.markdown(f"**Cycle** {t['cycle']} · **Créé le** {t['cree_le'][:19]} · **Rédigé par** {t['redige_par']}")
            st.markdown("**Capteurs qui rapprochent la panne (explication du modèle)**")
            st.table(pd.DataFrame(t["capteurs_en_cause"]).rename(columns={
                "capteur": "Capteur", "nom": "Mesure", "contribution_cycles": "Effet sur la RUL (cycles)"}))
            st.markdown(f"**Analyse**\n\n{t['analyse']}")
            st.markdown(f"**Actions**\n\n{t['actions']}")
            st.caption("Sections du manuel : " + ", ".join(t["sections_manuel"]))

else:
    st.caption("Exemples : « Quels moteurs sont critiques ? », « Pourquoi le moteur 31 est rouge ? »")
    if "chat" not in st.session_state:
        st.session_state.chat = []
    for role, txt in st.session_state.chat:
        st.chat_message(role).write(txt)
    q = st.chat_input("Votre question à l'agent de maintenance")
    if q:
        st.session_state.chat.append(("user", q))
        st.chat_message("user").write(q)
        with st.spinner("L'agent réfléchit..."):
            rep = demander_agent(q)
        st.session_state.chat.append(("assistant", rep))
        st.chat_message("assistant").write(rep)
