import base64
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(
    page_title="RailGuard Local",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded",
)

ROOT = Path(__file__).parent
ASSET_DIR = ROOT / "assets"

st.markdown("""
<style>
.stApp { background:#f4f8fc; color:#162335; }
[data-testid="stSidebar"] { background:#ffffff; border-right:1px solid #dce6ef; }
.block-container { max-width:1540px; padding-top:1rem; }
.hero {
  background:linear-gradient(135deg,#ffffff 0%,#eef6ff 45%,#eefaf5 100%);
  border:1px solid #d9e5ef; border-radius:26px; padding:26px 30px;
  box-shadow:0 12px 30px rgba(25,45,70,.06); margin-bottom:16px;
}
.hero h1 { margin:6px 0 7px; font-size:38px; color:#12253a; font-weight:900; }
.hero p { margin:0; color:#5d7186; font-size:15px; }
.eyebrow { font-size:12px; color:#236b8c; font-weight:900; letter-spacing:.14em; }
.section { font-size:21px; font-weight:900; color:#172a40; margin:22px 0 10px; }
.card {
  background:#fff; border:1px solid #dfe7ef; border-radius:18px; padding:16px;
  box-shadow:0 7px 20px rgba(20,43,68,.05);
}
.klabel { font-size:11px; text-transform:uppercase; letter-spacing:.08em; color:#74869a; font-weight:900; }
.kvalue { font-size:29px; color:#13263b; font-weight:900; margin-top:6px; }
.small { font-size:12px; color:#6e7f92; }
.notice {
  background:#fff8e8; border:1px solid #ecdcae; border-radius:14px;
  padding:13px 16px; color:#624e19;
}
[data-testid="stMetricValue"] { color:#12263b; }
[data-testid="stMetricLabel"] { color:#6a7c90; }
div[data-testid="stTabs"] button { font-weight:800; }
</style>
""", unsafe_allow_html=True)

REQUIRED = [
    "record_id","crossing_name","zone","observation_date","train_movements_24h",
    "peak_train_movements_hour","road_traffic_vehicles_hour","crossing_visibility_pct",
    "night_visibility_pct","warning_system_coverage_pct","barrier_coverage_pct",
    "surface_condition_pct","weather_risk_pct","fog_frequency_pct",
    "historical_incidents_12m","near_miss_reports_30d","speeding_signal_pct",
    "pedestrian_volume_hour","lighting_coverage_pct","response_readiness_pct",
    "data_completeness_pct","crossing_type"
]
NUMERIC = [c for c in REQUIRED if c not in {
    "record_id","crossing_name","zone","observation_date","crossing_type"
}]

def clamp(x, lo=0, hi=100):
    return float(np.clip(x, lo, hi))

def score_row(r):
    signals = {
        "Train exposure": clamp(r.train_movements_24h / 180 * 100),
        "Peak train pressure": clamp(r.peak_train_movements_hour / 18 * 100),
        "Road traffic exposure": clamp(r.road_traffic_vehicles_hour / 1300 * 100),
        "Visibility gap": 100 - clamp(r.crossing_visibility_pct),
        "Night-visibility gap": 100 - clamp(r.night_visibility_pct),
        "Warning-system gap": 100 - clamp(r.warning_system_coverage_pct),
        "Barrier gap": 100 - clamp(r.barrier_coverage_pct),
        "Surface-condition gap": 100 - clamp(r.surface_condition_pct),
        "Weather risk": clamp(r.weather_risk_pct),
        "Fog frequency": clamp(r.fog_frequency_pct),
        "Incident history": clamp(r.historical_incidents_12m / 10 * 100),
        "Near-miss signal": clamp(r.near_miss_reports_30d / 20 * 100),
        "Speeding signal": clamp(r.speeding_signal_pct),
        "Pedestrian exposure": clamp(r.pedestrian_volume_hour / 250 * 100),
        "Lighting gap": 100 - clamp(r.lighting_coverage_pct),
        "Response-readiness gap": 100 - clamp(r.response_readiness_pct),
        "Evidence gap": 100 - clamp(r.data_completeness_pct),
    }
    weights = {
        "Train exposure":.10, "Peak train pressure":.07, "Road traffic exposure":.10,
        "Visibility gap":.08, "Night-visibility gap":.05, "Warning-system gap":.10,
        "Barrier gap":.10, "Surface-condition gap":.03, "Weather risk":.07,
        "Fog frequency":.03, "Incident history":.08, "Near-miss signal":.06,
        "Speeding signal":.06, "Pedestrian exposure":.04, "Lighting gap":.05,
        "Response-readiness gap":.05, "Evidence gap":.03
    }
    score = float(np.clip(sum(signals[k] * weights[k] for k in signals), 0, 100))
    label = "Monitor" if score < 25 else "Review" if score < 50 else "High Review" if score < 75 else "Critical Review"
    top = sorted([(k, signals[k] * weights[k]) for k in signals], key=lambda x:x[1], reverse=True)[:5]
    explanation = " • ".join(f"{k}: {v:.0f} pts" for k,v in top)
    return pd.Series({
        "crossing_risk_score": round(score,1),
        "classification": label,
        "factor_explanation": explanation
    })

def validate(df):
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(missing))
    out = df.copy()
    out["observation_date"] = pd.to_datetime(out["observation_date"], errors="coerce")
    for c in NUMERIC:
        out[c] = pd.to_numeric(out[c], errors="coerce")
    out = out.dropna(subset=NUMERIC + ["observation_date","record_id","crossing_name","zone","crossing_type"])
    if out.empty:
        raise ValueError("No valid records remain after validation.")
    return out

@st.cache_data
def load_sample():
    return pd.read_csv(ROOT / "data/sample_railway_crossing_registry.csv")

def image_data_uri(filename):
    p = ASSET_DIR / filename
    if not p.exists():
        return ""
    mime = "image/png" if p.suffix.lower()==".png" else "image/jpeg"
    b64 = base64.b64encode(p.read_bytes()).decode()
    return f"data:{mime};base64,{b64}"

hero_img = image_data_uri("railway_crossing_hero.png")

st.markdown(f"""
<div class="hero">
  <div class="eyebrow">100% LOCAL · RAIL + ROAD SAFETY · EXPLAINABLE SCREENING</div>
  <h1>🚦 RailGuard Local</h1>
  <p>Advanced railway-crossing safety screening and infrastructure review workspace</p>
</div>
""", unsafe_allow_html=True)

if hero_img:
    st.image(hero_img, use_container_width=True, caption="Synthetic rail-crossing visual used only to enhance the local dashboard")

st.markdown(
    '<div class="notice"><b>Responsible-use boundary:</b> This dashboard screens aggregate crossing conditions for qualified safety review. It does not predict individual collisions with certainty, replace railway authorities, or authorize operational changes.</div>',
    unsafe_allow_html=True
)

with st.sidebar:
    st.markdown("### Data workspace")
    upload = st.file_uploader("Upload authorized crossing CSV", type=["csv"])
    st.caption("Local processing only • No external APIs")
    st.markdown("---")
    st.markdown("### Filters")

try:
    raw = pd.read_csv(upload) if upload is not None else load_sample()
    df = validate(raw)
except Exception as exc:
    st.error(str(exc))
    st.stop()

scores = df.apply(score_row, axis=1)
df = pd.concat([df.reset_index(drop=True), scores.reset_index(drop=True)], axis=1)

with st.sidebar:
    classes = sorted(df.classification.unique())
    sel_class = st.multiselect("Risk class", classes, default=classes)
    zones = sorted(df.zone.unique())
    sel_zone = st.multiselect("Zone", zones, default=zones)
    types = sorted(df.crossing_type.unique())
    sel_type = st.multiselect("Crossing type", types, default=types)
    lo, hi = st.slider("Risk score", 0, 100, (0, 100))
    query = st.text_input("Search crossing / record")

view = df[
    df.classification.isin(sel_class)
    & df.zone.isin(sel_zone)
    & df.crossing_type.isin(sel_type)
    & df.crossing_risk_score.between(lo, hi)
].copy()

if query:
    q = query.lower()
    view = view[
        view.crossing_name.str.lower().str.contains(q, na=False)
        | view.record_id.str.lower().str.contains(q, na=False)
    ]

st.markdown('<div class="section">Safety command center</div>', unsafe_allow_html=True)
kpis = [
    ("Visible crossings", len(view)),
    ("High + Critical", int(view.classification.isin(["High Review","Critical Review"]).sum())),
    ("Average risk", f"{view.crossing_risk_score.mean():.1f}/100" if len(view) else "—"),
    ("Incident signals", int((view.historical_incidents_12m > 0).sum())),
    ("Visibility gaps", int((view.crossing_visibility_pct < 75).sum())),
]
cols = st.columns(5)
for c, (lab, val) in zip(cols, kpis):
    c.markdown(f'<div class="card"><div class="klabel">{lab}</div><div class="kvalue">{val}</div></div>', unsafe_allow_html=True)

tabs = st.tabs(["Command Center","Exposure Matrix","Trend Lab","Crossing Review","Safety Scenario Lab","Export"])

with tabs[0]:
    st.markdown('<div class="section">Priority crossing register</div>', unsafe_allow_html=True)
    if len(view):
        show = [
            "record_id","crossing_name","zone","crossing_type","observation_date",
            "crossing_risk_score","classification","train_movements_24h",
            "road_traffic_vehicles_hour","historical_incidents_12m",
            "near_miss_reports_30d","factor_explanation"
        ]
        st.dataframe(view[show].sort_values("crossing_risk_score", ascending=False), use_container_width=True, hide_index=True)
    else:
        st.warning("No crossings match the current filters.")

    a,b = st.columns(2)
    with a:
        if len(view):
            fig = px.bar(
                view.nlargest(12,"crossing_risk_score"),
                x="crossing_risk_score", y="crossing_name",
                color="classification", orientation="h",
                title="Highest safety-screening signals"
            )
            fig.update_layout(template="simple_white", height=430)
            st.plotly_chart(fig, use_container_width=True)
    with b:
        if len(view):
            z = view.groupby("zone", as_index=False).agg(
                avg_risk=("crossing_risk_score","mean"),
                crossings=("record_id","count"),
                incidents=("historical_incidents_12m","sum")
            )
            fig = px.scatter(z, x="crossings", y="avg_risk", size="incidents", text="zone",
                             title="Zone-level crossing risk matrix")
            fig.update_traces(textposition="top center")
            fig.update_layout(template="simple_white", height=430)
            st.plotly_chart(fig, use_container_width=True)

with tabs[1]:
    st.markdown('<div class="section">Rail × road exposure matrix</div>', unsafe_allow_html=True)
    if len(view):
        fig = px.scatter(
            view, x="train_movements_24h", y="road_traffic_vehicles_hour",
            size="crossing_risk_score", color="classification", hover_name="crossing_name",
            hover_data=["visibility_gap" if "visibility_gap" in view.columns else "crossing_visibility_pct","historical_incidents_12m"],
            title="Train activity versus road traffic"
        )
        fig.update_layout(template="simple_white", height=460)
        st.plotly_chart(fig, use_container_width=True)

        fig = px.scatter(
            view, x="night_visibility_pct", y="warning_system_coverage_pct",
            size="crossing_risk_score", color="classification", hover_name="crossing_name",
            title="Night visibility versus warning-system coverage"
        )
        fig.update_layout(template="simple_white", height=460)
        st.plotly_chart(fig, use_container_width=True)

with tabs[2]:
    st.markdown('<div class="section">Safety trend laboratory</div>', unsafe_allow_html=True)
    if len(view):
        trend = view.groupby("observation_date", as_index=False).agg(
            avg_risk=("crossing_risk_score","mean"),
            incidents=("historical_incidents_12m","sum"),
            near_misses=("near_miss_reports_30d","sum"),
            traffic=("road_traffic_vehicles_hour","mean")
        )
        fig = px.line(trend, x="observation_date", y="avg_risk", markers=True,
                      title="Average crossing-risk screening over time")
        fig.update_layout(template="simple_white", height=350)
        st.plotly_chart(fig, use_container_width=True)

        fig = px.line(trend, x="observation_date", y=["incidents","near_misses"], markers=True,
                      title="Incident and near-miss signals over time")
        fig.update_layout(template="simple_white", height=350)
        st.plotly_chart(fig, use_container_width=True)

with tabs[3]:
    st.markdown('<div class="section">Crossing review</div>', unsafe_allow_html=True)
    if len(view):
        selected = st.selectbox("Select crossing", view.record_id.tolist())
        r = view[view.record_id == selected].iloc[0]
        st.markdown(
            f'<div class="card"><b>{r.crossing_name}</b> · {r.zone} · {r.crossing_type} · '
            f'<strong>{r.classification}</strong> · <strong>{r.crossing_risk_score:.1f}/100</strong>'
            f'<p class="small">{r.factor_explanation}</p></div>',
            unsafe_allow_html=True
        )
        q1,q2,q3,q4 = st.columns(4)
        q1.metric("Train moves / 24h", f"{r.train_movements_24h:.0f}")
        q2.metric("Road traffic / h", f"{r.road_traffic_vehicles_hour:.0f}")
        q3.metric("Incidents / 12m", f"{r.historical_incidents_12m:.0f}")
        q4.metric("Near misses / 30d", f"{r.near_miss_reports_30d:.0f}")

        details = pd.DataFrame({
            "Measure":[
                "Peak train movements","Crossing visibility","Night visibility",
                "Warning-system coverage","Barrier coverage","Surface condition",
                "Weather risk","Fog frequency","Speeding signal","Pedestrian volume",
                "Lighting coverage","Response readiness","Data completeness"
            ],
            "Value":[
                f"{r.peak_train_movements_hour:.0f}/h",f"{r.crossing_visibility_pct:.0f}%",
                f"{r.night_visibility_pct:.0f}%",f"{r.warning_system_coverage_pct:.0f}%",
                f"{r.barrier_coverage_pct:.0f}%",f"{r.surface_condition_pct:.0f}%",
                f"{r.weather_risk_pct:.0f}%",f"{r.fog_frequency_pct:.0f}%",
                f"{r.speeding_signal_pct:.0f}%",f"{r.pedestrian_volume_hour:.0f}/h",
                f"{r.lighting_coverage_pct:.0f}%",f"{r.response_readiness_pct:.0f}%",
                f"{r.data_completeness_pct:.0f}%"
            ]
        })
        st.dataframe(details, use_container_width=True, hide_index=True)

with tabs[4]:
    st.markdown('<div class="section">Safety intervention sandbox</div>', unsafe_allow_html=True)
    st.caption("Illustrative planning aid only; it does not estimate actual collision probability or certify an intervention.")
    if len(view):
        chosen = st.selectbox("Choose crossing", view.record_id.tolist(), key="scenario")
        r = view[view.record_id == chosen].iloc[0]
        s1,s2,s3 = st.columns(3)
        with s1:
            visibility_gain = st.slider("Visibility improvement", 0, 50, 15, 5)
        with s2:
            barrier_gain = st.slider("Barrier / warning improvement", 0, 50, 15, 5)
        with s3:
            speed_reduction = st.slider("Speed-environment reduction", 0, 40, 10, 5)
        projected = clamp(
            r.crossing_risk_score
            - visibility_gain*0.30
            - barrier_gain*0.40
            - speed_reduction*0.30
        )
        st.progress(int(projected), text=f"Illustrative projected screening score: {projected:.0f}/100")
        st.info("Use this only for comparing scenario levers. Final railway and road-safety decisions require authorized engineering and operational review.")

with tabs[5]:
    st.markdown('<div class="section">Export</div>', unsafe_allow_html=True)
    if len(view):
        st.download_button(
            "Download scored crossing CSV",
            view.to_csv(index=False).encode("utf-8"),
            "railguard_scored_crossings.csv",
            "text/csv"
        )
        st.download_button(
            "Download priority-only CSV",
            view[view.classification.isin(["High Review","Critical Review"])].to_csv(index=False).encode("utf-8"),
            "railguard_priority_crossings.csv",
            "text/csv"
        )

with st.expander("Responsible-use boundary"):
    st.write(
        "This platform is a screening and planning aid. It does not predict individual collisions with certainty, "
        "determine fault, certify railway safety, or authorize changes to train operations, crossing access, signage, "
        "barriers, speed controls, or emergency procedures."
    )
