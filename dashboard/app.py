"""Étape F : dashboard Streamlit de la flotte turbofan.

Lancer (sur l'EC2 turbofan-kafka, depuis ~/aws-project) :
    python3 -m streamlit run dashboard/app.py --server.port 8501 --server.address 0.0.0.0
"""
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import altair as alt
import boto3
import pandas as pd
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.explication import NOMS_CAPTEURS, contributions, par_capteur  # noqa: E402
from common.features import CAPTEURS, FENETRE, features_fenetre  # noqa: E402

REGION = "us-east-1"
s = boto3.Session(region_name=REGION)
COMPTE = s.client("sts").get_caller_identity()["Account"]
BUCKET = f"turbofan-pdm-{COMPTE}"
ddb = s.resource("dynamodb")

VERT, ORANGE, ROUGE, BLEU = "#2e9e5b", "#f08c00", "#e03131", "#1c7ed6"
COUL = {"vert": VERT, "orange": ORANGE, "rouge": ROUGE}
PRIO = {"P1": ROUGE, "P2": ORANGE, "P3": "#f5c518"}

st.set_page_config(page_title="Turbofan PdM", page_icon="✈️", layout="wide")
st.markdown(f"""
<style>
.block-container {{padding-top: 1.6rem;}}
.bandeau {{background: linear-gradient(90deg,#0b1f3a,#1c4e80); color:white; padding:18px 26px;
           border-radius:14px; margin-bottom:18px;}}
.bandeau h1 {{color:white; font-size:1.9rem; margin:0;}}
.bandeau p {{color:#c9d8ea; margin:4px 0 0 0;}}
.kpi {{background:white; border-radius:12px; padding:14px 18px; border:1px solid #e9ecef;
       box-shadow:0 1px 3px rgba(0,0,0,.06);}}
.kpi .v {{font-size:2rem; font-weight:700; line-height:1.1;}}
.kpi .l {{color:#6c757d; font-size:.85rem; text-transform:uppercase; letter-spacing:.04em;}}
.moteur {{border-radius:12px; padding:10px 12px; margin-bottom:10px; background:white;
          border:1px solid #e9ecef; border-left:6px solid; box-shadow:0 1px 2px rgba(0,0,0,.05);}}
.moteur .n {{font-weight:700; font-size:1rem;}}
.moteur .r {{font-size:1.5rem; font-weight:700;}}
.barre {{height:6px; border-radius:3px; background:#e9ecef; margin-top:6px;}}
.barre > div {{height:6px; border-radius:3px;}}
.badge {{display:inline-block; padding:2px 10px; border-radius:20px; color:white; font-weight:600;
         font-size:.8rem;}}
.ticket {{background:white; border:1px solid #e9ecef; border-radius:12px; padding:14px 18px;
          margin-bottom:12px; border-left:6px solid;}}
</style>""", unsafe_allow_html=True)


# ------------------------------------------------------------------ données
@st.cache_data(ttl=4)
def etat_flotte():
    df = pd.DataFrame(ddb.Table("turbofan-engine-state").scan().get("Items", []))
    if df.empty:
        return df
    df["unit"], df["cycle"], df["rul"] = df["unit"].astype(int), df["cycle"].astype(int), df["rul"].astype(float)
    return df.sort_values("rul")


@st.cache_data(ttl=8)
def tickets():
    items = ddb.Table("turbofan-tickets").scan().get("Items", [])
    return sorted(items, key=lambda t: t.get("cree_le", ""), reverse=True)


@st.cache_data(ttl=10)
def historique_complet():
    """Toutes les prédictions archivées dans S3 processed/predictions/ (lecture parallèle)."""
    s3 = s.client("s3")
    cles = [o["Key"] for p in s3.get_paginator("list_objects_v2").paginate(
        Bucket=BUCKET, Prefix="processed/predictions/") for o in p.get("Contents", [])]

    def lire(k):
        return [json.loads(l) for l in s3.get_object(Bucket=BUCKET, Key=k)["Body"].read().decode().splitlines()]
    with ThreadPoolExecutor(16) as ex:
        lignes = [p for lot in ex.map(lire, cles) for p in lot]
    return pd.DataFrame(lignes), len(cles)


def historique(unit):
    """Dernier passage (rejeu) du moteur : à partir de la dernière fois où il était au cycle 30."""
    df, _ = historique_complet()
    if df.empty:
        return df
    h = df[df["unit"] == unit].sort_values("ts")
    debuts = h.loc[h["cycle"] == FENETRE, "ts"]
    if not debuts.empty:
        h = h[h["ts"] >= debuts.max()]
    return h.drop_duplicates("cycle", keep="last").sort_values("cycle")


@st.cache_data(ttl=4)
def fenetre(unit):
    it = ddb.Table("turbofan-engine-window").get_item(Key={"unit": int(unit)}).get("Item")
    return json.loads(it["fenetre"]) if it else []


@st.cache_resource
def modele_arbres():
    try:
        return json.loads(s.client("s3").get_object(Bucket=BUCKET, Key="models/arbres.json")["Body"].read())
    except Exception:
        return None


def demander_agent(question, unit=None):
    rep = s.client("lambda").invoke(FunctionName="turbofan-agent",
                                    Payload=json.dumps({"question": question, "unit": unit}))
    res = json.loads(rep["Payload"].read())
    return res.get("reponse") or f"Erreur de l'agent : {res}"


def kpi(col, valeur, label, couleur="#212529"):
    col.markdown(f"<div class='kpi'><div class='l'>{label}</div>"
                 f"<div class='v' style='color:{couleur}'>{valeur}</div></div>", unsafe_allow_html=True)


def badge(texte, couleur):
    return f"<span class='badge' style='background:{couleur}'>{texte}</span>"


# ------------------------------------------------------------------ barre latérale
with st.sidebar:
    st.markdown("## ✈️ Turbofan PdM")
    st.caption("Maintenance prédictive · NASA C-MAPSS FD001 · XGBoost sur SageMaker")
    vue = st.radio("Navigation", ["🛩️ Flotte", "🔧 Moteur", "🎫 Tickets", "🤖 Agent IA", "🏗️ Pipeline",
                                  "📈 Modèle"], label_visibility="collapsed")
    st.divider()
    auto = st.toggle("Rafraîchissement auto (5 s)", value=False)
    if st.button("🔄 Rafraîchir maintenant", use_container_width=True):
        st.cache_data.clear()
    st.caption(f"Mise à jour : {datetime.now():%H:%M:%S}")
    st.markdown(f"{badge('vert', VERT)} RUL > 60<br>{badge('orange', ORANGE)} 30 – 60<br>"
                f"{badge('rouge', ROUGE)} RUL < 30", unsafe_allow_html=True)

df = etat_flotte()
tk = tickets()

st.markdown("<div class='bandeau'><h1>Maintenance prédictive de la flotte turbofan</h1>"
            "<p>Capteurs en temps réel → Kafka → Lambda → SageMaker (XGBoost) → DynamoDB → agent IA → "
            "tickets & alertes</p></div>", unsafe_allow_html=True)

# ------------------------------------------------------------------ FLOTTE
if vue == "🛩️ Flotte":
    if df.empty:
        st.info("Aucun moteur pour l'instant : lancez producer/replay.py sur l'EC2.")
    else:
        c = st.columns(6)
        kpi(c[0], len(df), "Moteurs suivis")
        kpi(c[1], int((df.statut == "vert").sum()), "Vert", VERT)
        kpi(c[2], int((df.statut == "orange").sum()), "Orange", ORANGE)
        kpi(c[3], int((df.statut == "rouge").sum()), "Rouge", ROUGE)
        kpi(c[4], sum(1 for t in tk if t.get("etat") == "ouvert"), "Tickets ouverts", BLEU)
        kpi(c[5], f"{df.rul.mean():.0f}", "RUL moyenne")
        st.write("")

        g1, g2 = st.columns([1, 2.3])
        with g1:
            st.markdown("##### Répartition de la flotte")
            rep = df.statut.value_counts().reindex(["vert", "orange", "rouge"]).fillna(0).reset_index()
            rep.columns = ["statut", "n"]
            donut = alt.Chart(rep).mark_arc(innerRadius=60, outerRadius=105).encode(
                theta="n:Q", color=alt.Color("statut:N", scale=alt.Scale(
                    domain=list(COUL), range=list(COUL.values())), legend=alt.Legend(orient="bottom")),
                tooltip=["statut", "n"])
            st.altair_chart(donut, use_container_width=True)
        with g2:
            st.markdown("##### RUL prédite par moteur (cycles avant panne)")
            base = alt.Chart(df).encode(x=alt.X("unit:N", title="Moteur", sort=alt.EncodingSortField("rul")))
            barres = base.mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
                y=alt.Y("rul:Q", title="RUL (cycles)", scale=alt.Scale(domain=[0, 130])),
                color=alt.Color("statut:N", scale=alt.Scale(domain=list(COUL), range=list(COUL.values())),
                                legend=None),
                tooltip=["unit", "cycle", alt.Tooltip("rul", format=".1f"), "statut"])
            seuils = alt.Chart(pd.DataFrame({"y": [30, 60], "s": ["rouge", "orange"]})).mark_rule(
                strokeDash=[6, 4]).encode(y="y:Q", color=alt.Color("s:N", scale=alt.Scale(
                    domain=list(COUL), range=list(COUL.values())), legend=None))
            st.altair_chart((barres + seuils).properties(height=300), use_container_width=True)

        st.markdown("##### État de chaque moteur")
        cols = st.columns(6)
        for i, r in enumerate(df.itertuples()):
            couleur = COUL.get(r.statut, "#adb5bd")
            cols[i % 6].markdown(
                f"<div class='moteur' style='border-left-color:{couleur}'>"
                f"<div class='n'>Moteur {r.unit} {badge(r.statut, couleur)}</div>"
                f"<div class='r' style='color:{couleur}'>{r.rul:.0f} <span style='font-size:.8rem;"
                f"color:#6c757d'>cycles</span></div><div style='color:#6c757d;font-size:.8rem'>vol n° {r.cycle}</div>"
                f"<div class='barre'><div style='width:{min(100, r.rul / 1.25):.0f}%;background:{couleur}'></div>"
                f"</div></div>", unsafe_allow_html=True)

# ------------------------------------------------------------------ MOTEUR
elif vue == "🔧 Moteur":
    if df.empty:
        st.info("Aucun moteur pour l'instant.")
    else:
        unit = st.selectbox("Choisir un moteur", sorted(df.unit), format_func=lambda u: f"Moteur {u}")
        r = df[df.unit == unit].iloc[0]
        couleur = COUL[r.statut]
        c = st.columns(4)
        kpi(c[0], f"{r.rul:.0f}", "RUL prédite (cycles)", couleur)
        kpi(c[1], r.cycle, "Vols effectués")
        kpi(c[2], r.statut.upper(), "Statut", couleur)
        tkm = [t for t in tk if int(t["unit"]) == int(unit)]
        kpi(c[3], tkm[0]["priorite"] if tkm else "–", "Ticket", PRIO.get(tkm[0]["priorite"]) if tkm else "#adb5bd")
        st.write("")

        h = historique(int(unit))
        st.markdown("##### Trajectoire de la RUL prédite vol après vol")
        if h.empty:
            st.caption("Historique indisponible (S3 processed/predictions/).")
        else:
            xmin, xmax = int(h.cycle.min()), int(h.cycle.max())
            zones = alt.Chart(pd.DataFrame({"y0": [0, 30, 60], "y1": [30, 60, 135],
                                            "zone": ["rouge", "orange", "vert"]})).mark_rect(opacity=.12).encode(
                y="y0:Q", y2="y1:Q", color=alt.Color("zone:N", scale=alt.Scale(
                    domain=list(COUL), range=list(COUL.values())), legend=None))
            ligne = alt.Chart(h).mark_line(color="#0b1f3a", strokeWidth=2.5).encode(
                x=alt.X("cycle:Q", title="Vol (cycle)", scale=alt.Scale(domain=[xmin, xmax])),
                y=alt.Y("rul:Q", title="RUL prédite (cycles)", scale=alt.Scale(domain=[0, 135])),
                tooltip=["cycle", alt.Tooltip("rul", format=".1f"), "statut"])
            alerte = h[h.statut == "rouge"].head(1)
            pt = alt.Chart(alerte).mark_point(size=180, color=ROUGE, filled=True).encode(x="cycle:Q", y="rul:Q")
            txt = alt.Chart(alerte).mark_text(dy=-16, color=ROUGE, fontWeight="bold").encode(
                x="cycle:Q", y="rul:Q", text=alt.value("⚠ passage au rouge"))
            st.altair_chart((zones + ligne + pt + txt).properties(height=320), use_container_width=True)

        fen = fenetre(unit)
        g1, g2 = st.columns(2)
        with g1:
            st.markdown("##### Pourquoi cette RUL ? (explication du modèle)")
            m = modele_arbres()
            if m and len(fen) >= FENETRE:
                pred, biais, contrib = contributions(m, features_fenetre(fen[-FENETRE:]))
                cap = pd.DataFrame([{"capteur": f"{k} · {NOMS_CAPTEURS[k].split(' - ')[1]}", "effet": v}
                                    for k, v in par_capteur(contrib).items()])
                cap = cap.reindex(cap.effet.abs().sort_values(ascending=False).index).head(8)
                barres = alt.Chart(cap).mark_bar().encode(
                    x=alt.X("effet:Q", title="Effet sur la RUL (cycles)"),
                    y=alt.Y("capteur:N", sort=alt.EncodingSortField("effet"), title=None),
                    color=alt.condition("datum.effet < 0", alt.value(ROUGE), alt.value(VERT)),
                    tooltip=["capteur", alt.Tooltip("effet", format="+.1f")])
                st.altair_chart(barres.properties(height=300), use_container_width=True)
                st.caption(f"RUL moyenne de la flotte {biais:.0f} cycles ; somme des effets → RUL {pred:.0f}. "
                           "Rouge = rapproche la panne.")
            else:
                st.caption("Explication disponible quand le moteur a 30 vols et que models/arbres.json existe.")
        with g2:
            st.markdown("##### Capteurs sur les 30 derniers vols (normalisés)")
            if len(fen) >= 2:
                cap_top = ["s3", "s4", "s7", "s11", "s12", "s15"]
                lf = pd.DataFrame(fen)[cap_top]
                lf = (lf - lf.mean()) / lf.std().replace(0, 1)
                lf["vol"] = range(int(r.cycle) - len(lf) + 1, int(r.cycle) + 1)
                lf = lf.melt("vol", var_name="capteur", value_name="z")
                lf["capteur"] = lf.capteur.map(lambda c: f"{c} · {NOMS_CAPTEURS[c].split(' - ')[0]}")
                st.altair_chart(alt.Chart(lf).mark_line(point=False).encode(
                    x=alt.X("vol:Q", title="Vol"), y=alt.Y("z:Q", title="écart (σ)"),
                    color=alt.Color("capteur:N", legend=alt.Legend(orient="bottom", columns=3)),
                    tooltip=["capteur", "vol", alt.Tooltip("z", format=".2f")]).properties(height=300),
                    use_container_width=True)

        if tkm:
            t = tkm[0]
            st.markdown(f"<div class='ticket' style='border-left-color:{PRIO[t['priorite']]}'>"
                        f"<b>{t['ticket_id']}</b> {badge(t['priorite'], PRIO[t['priorite']])} · {t['composant']}"
                        f"<br><span style='color:#495057'>{t['analyse']}</span></div>", unsafe_allow_html=True)
        if st.button("🤖 Demander à l'agent IA d'analyser ce moteur"):
            with st.spinner("L'agent consulte les capteurs, l'explication du modèle et le manuel..."):
                st.info(demander_agent(f"Que faire pour le moteur {unit} ?", int(unit)))

# ------------------------------------------------------------------ TICKETS
elif vue == "🎫 Tickets":
    if not tk:
        st.info("Aucun ticket : un ticket est créé automatiquement par l'agent quand un moteur passe au rouge.")
    else:
        c = st.columns(4)
        kpi(c[0], len(tk), "Tickets")
        for col, p in zip(c[1:], ("P1", "P2", "P3")):
            kpi(col, sum(1 for t in tk if t["priorite"] == p), f"Priorité {p}", PRIO[p])
        st.write("")
        for t in tk:
            couleur = PRIO.get(t["priorite"], "#adb5bd")
            st.markdown(f"<div class='ticket' style='border-left-color:{couleur}'>"
                        f"<b style='font-size:1.05rem'>{t['ticket_id']}</b> &nbsp; {badge(t['priorite'], couleur)}"
                        f" &nbsp; Moteur <b>{t['unit']}</b> · vol {t['cycle']} · RUL <b>{float(t['rul']):.0f}</b>"
                        f" · {t['composant']}<br><span style='color:#868e96;font-size:.85rem'>créé le "
                        f"{t['cree_le'][:16].replace('T', ' ')} · {t['redige_par']}</span></div>",
                        unsafe_allow_html=True)
            with st.expander("Voir le détail du ticket"):
                a, b = st.columns([1, 1.3])
                cap = pd.DataFrame(t["capteurs_en_cause"])
                if not cap.empty:
                    cap["contribution_cycles"] = cap.contribution_cycles.astype(float)
                    a.altair_chart(alt.Chart(cap).mark_bar(color=ROUGE).encode(
                        x=alt.X("contribution_cycles:Q", title="Effet sur la RUL (cycles)"),
                        y=alt.Y("nom:N", sort="x", title=None)).properties(height=180), use_container_width=True)
                b.markdown(f"**Analyse**\n\n{t['analyse']}\n\n**Actions**\n\n{t['actions']}")
                st.caption("Sections du manuel : " + ", ".join(t["sections_manuel"]))

# ------------------------------------------------------------------ AGENT
elif vue == "🤖 Agent IA":
    st.markdown("##### Discuter avec l'agent de maintenance")
    st.caption("Agent LangGraph : historique · explication du modèle · manuel (RAG) · tickets · alertes")
    if "chat" not in st.session_state:
        st.session_state.chat = []
    suggestions = ["Quels moteurs sont critiques ?", "État de la flotte",
                   f"Pourquoi le moteur {int(df.unit.iloc[0]) if not df.empty else 31} est rouge ?",
                   "C'est quoi s11 ?"]
    cols = st.columns(len(suggestions))
    clic = next((q for col, q in zip(cols, suggestions) if col.button(q, use_container_width=True)), None)
    for role, txt in st.session_state.chat:
        st.chat_message(role, avatar="🧑‍🔧" if role == "user" else "🤖").markdown(txt)
    q = st.chat_input("Votre question à l'agent de maintenance") or clic
    if q:
        st.session_state.chat.append(("user", q))
        st.chat_message("user", avatar="🧑‍🔧").markdown(q)
        with st.spinner("L'agent réfléchit..."):
            rep = demander_agent(q)
        st.session_state.chat.append(("assistant", rep))
        st.chat_message("assistant", avatar="🤖").markdown(rep)

# ------------------------------------------------------------------ PIPELINE
elif vue == "🏗️ Pipeline":
    hist, nb_fichiers = historique_complet()
    c = st.columns(4)
    kpi(c[0], f"{len(hist):,}".replace(",", " "), "Prédictions archivées (S3)", BLEU)
    kpi(c[1], nb_fichiers, "Lots traités par Lambda")
    kpi(c[2], len(df), "Moteurs (DynamoDB)")
    kpi(c[3], len(tk), "Tickets rédigés par l'agent", ROUGE)
    st.write("")
    st.markdown("##### Architecture déployée sur AWS (us-east-1)")
    st.graphviz_chart(f"""
digraph {{
  rankdir=LR; bgcolor="transparent"; node [shape=box style="rounded,filled" fontname="Helvetica" fontsize=11];
  edge [color="#495057"];
  p [label="Producteur\\nreplay.py\\n(C-MAPSS FD001)" fillcolor="#e7f5ff"];
  k [label="Kafka (EC2)\\ntopic engine-telemetry" fillcolor="#e7f5ff"];
  b [label="Pont\\nbridge.py" fillcolor="#e7f5ff"];
  l [label="Lambda\\nturbofan-processor\\nfenêtre 30 vols · 56 features" fillcolor="#fff4e6"];
  sm [label="SageMaker endpoint\\nXGBoost · RUL" fillcolor="#fff4e6"];
  d [label="DynamoDB\\nétat · fenêtres · tickets\\n{len(df)} moteurs" fillcolor="#ebfbee"];
  s3 [label="S3 raw / processed\\n{len(hist)} prédictions" fillcolor="#ebfbee"];
  g [label="Glue + Athena\\nSQL" fillcolor="#ebfbee"];
  a [label="Agent IA (LangGraph)\\nSHAP · RAG manuel · LLM" fillcolor="#f3f0ff"];
  sns [label="SNS\\nemail ticket" fillcolor="#fff5f5"];
  ev [label="EventBridge\\nrapport 8 h" fillcolor="#f8f9fa"];
  ds [label="Dashboard\\nStreamlit" fillcolor="#fff5f5"];
  p -> k -> b -> l -> sm; sm -> l [style=dashed label="RUL"];
  l -> d; l -> s3 -> g; l -> a [label="passage au rouge" fontcolor="#e03131" color="#e03131"];
  a -> d [label="ticket"]; a -> sns; ev -> sns; d -> ds; s3 -> ds; ds -> a [style=dashed label="chat"];
}}""", use_container_width=True)
    st.markdown("""
| Brique | Service AWS | Rôle |
|---|---|---|
| Ingestion | Kafka (Docker sur EC2 t3.small) | 1 message JSON par vol et par moteur, clé = moteur (ordre garanti) |
| Traitement | Lambda `turbofan-processor` | fenêtre glissante de 30 vols, 56 features, appel du modèle, statut |
| Modèle | SageMaker Training Job + endpoint ml.m5.large | XGBoost, RMSE test 12,96 cycles |
| Stockage | DynamoDB + S3 + Glue/Athena | état temps réel, historique brut et prédictions, requêtes SQL |
| Agent IA | Lambda `turbofan-agent` (LangGraph) | explication (SHAP), manuel (RAG), ticket, email |
| Automatisation | EventBridge + SNS | rapport quotidien 8 h, alertes email |
""")

# ------------------------------------------------------------------ MODÈLE
else:
    c = st.columns(4)
    kpi(c[0], "12,96", "RMSE test (cycles)", VERT)
    kpi(c[1], "236", "Score NASA", VERT)
    kpi(c[2], "56", "Features (14 capteurs × 4)")
    kpi(c[3], "30", "Vols par fenêtre")
    st.write("")
    g1, g2 = st.columns(2)
    with g1:
        st.markdown("##### Comparaison des modèles (FD001, 100 moteurs de test)")
        comp = pd.DataFrame({"modèle": ["Naïf (moyenne)", "CNN 1D", "LSTM", "XGBoost (retenu)"],
                             "RMSE": [41.7, 16.1, 15.2, 12.96]})
        st.altair_chart(alt.Chart(comp).mark_bar(cornerRadiusEnd=4).encode(
            x=alt.X("RMSE:Q", title="RMSE (cycles) - plus bas = meilleur"),
            y=alt.Y("modèle:N", sort="-x", title=None),
            color=alt.condition("datum['modèle'] == 'XGBoost (retenu)'", alt.value(VERT), alt.value("#adb5bd")),
            tooltip=["modèle", "RMSE"]).properties(height=220), use_container_width=True)
        st.caption("XGBoost : le plus précis, rapide, explicable (SHAP) et simple à servir sur SageMaker.")
    with g2:
        st.markdown("##### Importance globale des capteurs (flotte actuelle)")
        m = modele_arbres()
        effets = []
        if m and not df.empty:
            for u in df.unit:
                f = fenetre(u)
                if len(f) >= FENETRE:
                    _, _, ct = contributions(m, features_fenetre(f[-FENETRE:]))
                    effets += [{"capteur": f"{k} · {NOMS_CAPTEURS[k].split(' - ')[0]}", "effet": abs(v)}
                               for k, v in par_capteur(ct).items()]
        if effets:
            imp = pd.DataFrame(effets).groupby("capteur", as_index=False).effet.mean()
            st.altair_chart(alt.Chart(imp).mark_bar(color=BLEU, cornerRadiusEnd=4).encode(
                x=alt.X("effet:Q", title="|effet moyen| sur la RUL (cycles)"),
                y=alt.Y("capteur:N", sort="-x", title=None)).properties(height=300), use_container_width=True)
            st.caption("Les capteurs du compresseur HPC (T30, Ps30, phi, T50) dominent : cohérent avec FD001 "
                       "(panne HPC).")
        else:
            st.caption("Disponible quand des moteurs ont au moins 30 vols.")
    st.markdown("""
**Pipeline du modèle** : 14 capteurs utiles · fenêtre glissante de 30 vols · pour chaque capteur : moyenne,
écart-type, pente, dernière valeur · RUL plafonnée à 125 · entraînement SageMaker (XGBoost 1.7, ml.m5.large,
early stopping) · validation sur 20 moteurs jamais vus · test officiel NASA sur 100 moteurs.
Les **mêmes** features (`common/features.py`) sont calculées à l'entraînement et dans la Lambda.
""")

if auto:
    time.sleep(5)
    st.cache_data.clear()
    st.rerun()
