import json

import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

MODEL_PATH = "model/stacking_model.pkl"
METRICS_PATH = "model/metrics.json"
FEATURE_IMPORTANCE_PATH = "model/feature_importance.csv"

TRANSPORT_FACTORS = {
    "Car": 0.21,
    "Bus": 0.10,
    "Train": 0.04,
    "EV": 0.05,
    "Walk": 0.0,
    "Cycle": 0.0,
    "Bike": 0.12,
}

ELECTRICITY_FACTORS = {
    "India": {"Delhi": 0.82, "Gujarat": 0.78, "Karnataka": 0.70, "Maharashtra": 0.85},
    "USA": {"California": 0.40, "Texas": 0.65, "New York": 0.30, "Florida": 0.75},
}

INDIA_AVG = 8
GLOBAL_AVG = 13
LOW_THRESHOLD = 6
HIGH_THRESHOLD = 11


@st.cache_resource
def load_artifacts():
    model = joblib.load(MODEL_PATH)
    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        metrics_payload = json.load(f)
    feature_importance = pd.read_csv(FEATURE_IMPORTANCE_PATH)
    return model, metrics_payload, feature_importance


def rec_card(title, desc=""):
    st.markdown(
        f"""
        <div class="rec-card">
            <div class="rec-title">{title}</div>
            <div class="rec-sub">{desc}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def classify_impact(footprint):
    if footprint < LOW_THRESHOLD:
        return "Low"
    if footprint <= HIGH_THRESHOLD:
        return "Medium"
    return "High"


def compute_emissions(location, state, transport, dist, elec, ren, waste, screen):
    elec_factor = ELECTRICITY_FACTORS[location][state]
    return {
        "Transport": dist * TRANSPORT_FACTORS[transport],
        "Electricity": elec * (1 - ren / 100) * elec_factor,
        "Waste": waste * 0.45,
        "Digital": screen * 0.02,
    }


def build_recommendations(location, state, transport, dist, food, elec, ren, waste, screen, eco):
    recs = []

    if transport == "Car":
        recs.append(("Shift to Public Transport", "Use metro or bus 2 to 3 days per week", dist * 0.15))
        if location == "India" and state == "Delhi":
            recs.append(("Use Delhi Metro", "Low-carbon commuting option for daily travel", dist * 0.18))
        else:
            recs.append(("Prefer Rail Transit", "Use subway or train where available", dist * 0.12))

    if food == "Non-Veg":
        recs.append(("Reduce Meat Consumption", "Start with 2 vegetarian days each week", 1.2))
        recs.append(("Switch Protein Sources", "Try lentils, tofu, or other plant proteins", 0.8))
    elif food == "Mixed":
        recs.append(("Increase Plant-Based Meals", "Shift your diet toward more vegetarian meals", 0.6))

    if ren < 30:
        recs.append(("Increase Renewable Usage", "Adopt solar or switch to a greener electricity plan", (30 - ren) * 0.02))
        if location == "India":
            recs.append(("Use Government Solar Support", "Explore MNRE subsidy-backed options", 0.5))

    if elec > 10:
        recs.append(("Reduce Electricity Usage", "Use LED lighting and efficient appliances", 0.6))

    if waste > 1:
        recs.append(("Reduce Waste", "Segregate waste and compost organics", 0.5))
        recs.append(("Cut Plastic Usage", "Avoid single-use packaging and bottles", 0.3))

    if screen > 6:
        recs.append(("Reduce Screen Time", "Trim non-essential device usage", 0.2))

    if eco < 3:
        recs.append(("Increase Eco Actions", "Use reusable products and conserve energy", 0.4))

    if not recs:
        recs.append(("You are already doing well", "Your current inputs reflect relatively lower-impact choices", 0.0))

    return sorted(recs, key=lambda item: -item[2])


st.set_page_config(page_title="CarbonIQ", page_icon="🌍", layout="wide")
model, metrics_payload, feature_importance = load_artifacts()
metrics = metrics_payload["metrics"]
comparison = metrics_payload["comparison"]

st.markdown(
    """
    <style>
    .rec-card {
        background: linear-gradient(135deg, #161b22, #0d1117);
        border: 1px solid #30363d;
        border-left: 4px solid #2ea043;
        padding: 12px 16px;
        border-radius: 10px;
        margin-bottom: 10px;
    }
    .rec-title {
        font-weight: 600;
        font-size: 0.95rem;
    }
    .rec-sub {
        font-size: 0.82rem;
        color: #8b949e;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("CarbonIQ - Smart Carbon Analyzer")
st.caption("ML-powered estimate of daily personal carbon footprint with scenario analysis and targeted recommendations.")

c1, c2 = st.columns(2)
location = c1.selectbox("Country", list(ELECTRICITY_FACTORS.keys()))
state = c2.selectbox("State", list(ELECTRICITY_FACTORS[location].keys()))

col1, col2, col3 = st.columns(3)
with col1:
    day = st.selectbox("Day Type", ["Weekday", "Weekend"])
    transport = st.selectbox("Transport", list(TRANSPORT_FACTORS.keys()))
    dist = st.slider("Distance (km)", 0.0, 150.0, 15.0)
with col2:
    food = st.selectbox("Diet", ["Veg", "Mixed", "Non-Veg"])
    elec = st.slider("Electricity (kWh)", 0.0, 30.0, 6.0)
    ren = st.slider("Renewable Usage (%)", 0, 100, 10)
with col3:
    waste = st.slider("Waste (kg)", 0.0, 5.0, 0.6)
    screen = st.slider("Screen Time (hours)", 0.0, 16.0, 4.0)
    eco = st.slider("Eco Actions", 0, 10, 2)

df_input = pd.DataFrame(
    [
        {
            "distance_km": dist,
            "electricity_kwh": elec,
            "renewable_usage_pct": ren,
            "screen_time_hours": screen,
            "waste_generated_kg": waste,
            "eco_actions": eco,
            "day_type": day,
            "transport_mode": transport,
            "food_type": food,
        }
    ]
)

pred = float(model.predict(df_input)[0])
annual = pred * 365
trees = int(annual / 21.7)
impact_level = classify_impact(pred)
emissions = compute_emissions(location, state, transport, dist, elec, ren, waste, screen)

k1, k2, k3, k4 = st.columns(4)
k1.metric("Daily CO2", f"{pred:.2f} kg")
k2.metric("Monthly CO2", f"{pred * 30:.0f} kg")
k3.metric("Annual CO2", f"{annual:.0f} kg")
k4.metric("Impact Level", impact_level)

st.info(
    f"Offset insight: approximately {trees} trees per year would be needed to balance this footprint."
)
st.write(
    f"Model: {metrics_payload['model_name']} | R2: {metrics['R2']:.3f} | "
    f"MAE: {metrics['MAE']:.2f} | RMSE: {metrics['RMSE']:.2f}"
)

t1, t2, t3, t4, t5 = st.tabs(
    ["Breakdown", "Comparison", "What-If", "Recommendations", "Model Insights"]
)

with t1:
    fig = go.Figure(
        go.Pie(labels=list(emissions.keys()), values=list(emissions.values()), hole=0.6)
    )
    fig.update_layout(margin=dict(t=20, b=20, l=20, r=20))
    st.plotly_chart(fig, use_container_width=True)

with t2:
    labels = ["You", "India Avg", "Global Avg"]
    values = [pred, INDIA_AVG, GLOBAL_AVG]
    fig = go.Figure(
        go.Bar(x=labels, y=values, text=[f"{v:.2f}" for v in values], textposition="outside")
    )
    fig.update_layout(yaxis_title="kg CO2 / day")
    st.plotly_chart(fig, use_container_width=True)

with t3:
    wi_transport = st.selectbox("Alternative Transport", list(TRANSPORT_FACTORS.keys()), index=list(TRANSPORT_FACTORS.keys()).index(transport))
    wi_ren = st.slider("Alternative Renewable Usage (%)", 0, 100, min(ren + 40, 100))
    scenario = df_input.copy()
    scenario["transport_mode"] = wi_transport
    scenario["renewable_usage_pct"] = wi_ren
    scenario_pred = float(model.predict(scenario)[0])
    saving = pred - scenario_pred
    st.metric("Scenario CO2", f"{scenario_pred:.2f} kg/day", delta=f"{saving:.2f} kg/day")

with t4:
    st.subheader("Smart Recommendations")
    for title, desc, impact in build_recommendations(
        location, state, transport, dist, food, elec, ren, waste, screen, eco
    ):
        rec_card(f"{title} - Save ~{impact:.2f} kg CO2/day", desc)

with t5:
    top_features = feature_importance.head(8).sort_values("importance")
    fig = px.bar(
        top_features,
        x="importance",
        y="feature",
        orientation="h",
        title="Top Drivers From Permutation Importance",
    )
    fig.update_layout(yaxis_title="", xaxis_title="Impact on model error")
    st.plotly_chart(fig, use_container_width=True)

    comparison_df = (
        pd.DataFrame(comparison)
        .T.reset_index()
        .rename(columns={"index": "Model"})
        .sort_values("MAE")
    )
    st.dataframe(comparison_df, use_container_width=True, hide_index=True)
