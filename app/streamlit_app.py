import warnings
warnings.filterwarnings("ignore", category=UserWarning)

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap

# Page setup
st.set_page_config(page_title="UPI Fraud Shield", page_icon="🛡️", layout="centered")

st.title("🛡️ UPI Fraud Shield")
st.write("Real-Time UPI Fraud Risk Scoring, Decision Engine & SHAP Customer Alerts")

# 1. Load saved model and feature list
@st.cache_resource
def load_assets():
    model = joblib.load("models/lgb_fraud_model.pkl")
    features = joblib.load("models/model_features.pkl")
    explainer = shap.TreeExplainer(model)
    return model, features, explainer

model, model_features, explainer = load_assets()

# All 28 States + 8 Union Territories with major cities
INDIA_STATES_CITIES = {
    "Andhra Pradesh": ["Visakhapatnam", "Vijayawada", "Guntur", "Tirupati", "Nellore"],
    "Arunachal Pradesh": ["Itanagar", "Naharlagun", "Pasighat", "Tawang"],
    "Assam": ["Guwahati", "Silchar", "Dibrugarh", "Jorhat"],
    "Bihar": ["Patna", "Gaya", "Bhagalpur", "Muzaffarpur"],
    "Chhattisgarh": ["Raipur", "Bhilai", "Bilaspur", "Korba"],
    "Goa": ["Panaji", "Margao", "Vasco da Gama", "Mapusa"],
    "Gujarat": ["Ahmedabad", "Surat", "Vadodara", "Rajkot"],
    "Haryana": ["Gurugram", "Faridabad", "Panipat", "Ambala"],
    "Himachal Pradesh": ["Shimla", "Dharamshala", "Solan", "Mandi"],
    "Jharkhand": ["Ranchi", "Jamshedpur", "Dhanbad", "Bokaro"],
    "Karnataka": ["Bengaluru", "Mysuru", "Mangaluru", "Hubballi"],
    "Kerala": ["Kochi", "Thiruvananthapuram", "Kozhikode", "Thrissur"],
    "Madhya Pradesh": ["Indore", "Bhopal", "Jabalpur", "Gwalior"],
    "Maharashtra": ["Mumbai", "Pune", "Nagpur", "Nashik", "Thane"],
    "Manipur": ["Imphal", "Thoubal", "Bishnupur"],
    "Meghalaya": ["Shillong", "Tura", "Jowai"],
    "Mizoram": ["Aizawl", "Lunglei", "Champhai"],
    "Nagaland": ["Kohima", "Dimapur", "Mokokchung"],
    "Odisha": ["Bhubaneswar", "Cuttack", "Rourkela", "Brahmapur", "Puri"],
    "Punjab": ["Ludhiana", "Amritsar", "Jalandhar", "Patiala"],
    "Rajasthan": ["Jaipur", "Jodhpur", "Udaipur", "Kota"],
    "Sikkim": ["Gangtok", "Namchi", "Gyalshing"],
    "Tamil Nadu": ["Chennai", "Coimbatore", "Madurai", "Tiruchirappalli"],
    "Telangana": ["Hyderabad", "Warangal", "Nizamabad", "Karimnagar"],
    "Tripura": ["Agartala", "Udaipur", "Dharmanagar"],
    "Uttar Pradesh": ["Lucknow", "Noida", "Kanpur", "Varanasi", "Agra"],
    "Uttarakhand": ["Dehradun", "Haridwar", "Haldwani", "Rishikesh"],
    "West Bengal": ["Kolkata", "Howrah", "Siliguri", "Durgapur"],
    # Union Territories
    "Andaman & Nicobar Islands": ["Port Blair"],
    "Chandigarh": ["Chandigarh"],
    "Dadra & Nagar Haveli and Daman & Diu": ["Daman", "Silvassa", "Diu"],
    "Delhi (NCT)": ["Delhi", "New Delhi"],
    "Jammu & Kashmir": ["Srinagar", "Jammu", "Anantnag"],
    "Ladakh": ["Leh", "Kargil"],
    "Lakshadweep": ["Kavaratti"],
    "Puducherry": ["Puducherry", "Karaikal"],
}

REASON_MAP = {
    "amount": "Unusually high transaction amount",
    "amount_to_avg_ratio": "Amount is much higher than your usual spending",
    "is_odd_hour": "Transaction initiated during odd hours (12 AM - 4 AM)",
    "hour": "Unusual time of day for this transaction",
    "is_new_payee": "First-time payment to an unfamiliar payee",
    "is_new_device": "Transaction attempted from a new or unrecognized device",
    "is_rapid_txn": "Multiple rapid transactions detected within minutes",
    "mins_since_last_txn": "Very short gap since your previous transaction",
    "is_high_round_amount": "High round-figure amount common in UPI scams",
    "transaction_type_COLLECT_REQ": "High-risk UPI Collect Request detected",
    "transaction_type_P2P": "Direct peer-to-peer transfer risk",
    "is_device_missing": "Device information is missing or masked",
    "merchant_category_Unknown": "Unverified or missing merchant category",
    "merchant_category_Peer_Transfer": "High-risk direct transfer to an individual account",
}

def make_decision(score):
    if score < 0.35:
        return "Allow"
    elif score <= 0.75:
        return "Smart Hold"
    else:
        return "Block"

# 2. Initialize default form values in session_state
DEFAULTS = {
    "amount": 500.0,
    "user_avg_amount": 1000.0,
    "hour": 14,
    "mins_since_last_txn": 60.0,
    "txn_type": "P2M",
    "upi_app": "GPay",
    "state": "Telangana",
    "city": "Hyderabad",
    "is_new_payee": False,
    "is_new_device": False,
    "analyzed": False,
}

for key, val in DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = val

# Reset callback: wipes old form inputs and hides old output
def reset_form():
    for key, val in DEFAULTS.items():
        st.session_state[key] = val

# 3. User Input Form
st.subheader("Enter Live UPI Transaction Details")

col1, col2 = st.columns(2)

with col1:
    st.number_input("Transaction Amount (₹)", min_value=1.0, max_value=100000.0, step=100.0, key="amount")
    st.number_input("User's Usual Avg Amount (₹)", min_value=10.0, max_value=50000.0, step=100.0, key="user_avg_amount")
    st.slider("Hour of Day (0 = Midnight, 23 = 11 PM)", 0, 23, key="hour")
    st.number_input("Minutes Since Last Transaction", min_value=0.0, max_value=10000.0, step=1.0, key="mins_since_last_txn")

with col2:
    st.selectbox("Transaction Type", ["P2P", "P2M", "COLLECT_REQ", "QR_SCAN"], key="txn_type")
    st.selectbox("UPI App", ["GPay", "PhonePe", "Paytm", "BHIM", "CredUPI", "AmazonPay"], key="upi_app")

    selected_state = st.selectbox("State / UT", list(INDIA_STATES_CITIES.keys()), key="state")
    cities_in_state = INDIA_STATES_CITIES[selected_state]

    # If user switches state, automatically pick the first city in that new state
    if st.session_state["city"] not in cities_in_state:
        st.session_state["city"] = cities_in_state[0]

    st.selectbox("City", cities_in_state, key="city")
    st.checkbox("New Payee (First time paying this person)?", key="is_new_payee")
    st.checkbox("New / Unrecognized Device?", key="is_new_device")

# Analyze button
if st.button("Analyze Transaction", type="primary"):
    st.session_state["analyzed"] = True

# 4. Run Prediction & Display Results
if st.session_state["analyzed"]:
    amount = st.session_state["amount"]
    user_avg_amount = st.session_state["user_avg_amount"]
    hour = st.session_state["hour"]
    mins_since_last_txn = st.session_state["mins_since_last_txn"]
    txn_type = st.session_state["txn_type"]
    upi_app = st.session_state["upi_app"]
    city = st.session_state["city"]
    is_new_payee = st.session_state["is_new_payee"]
    is_new_device = st.session_state["is_new_device"]

    # Build behavioral features
    is_odd_hour = 1 if 0 <= hour <= 4 else 0
    amount_to_avg_ratio = amount / (user_avg_amount + 1)
    is_rapid_txn = 1 if mins_since_last_txn <= 5 else 0
    is_high_round_amount = 1 if (amount >= 4000 and (amount % 500 == 0 or amount % 1000 == 999)) else 0
    merchant_category = "Peer_Transfer" if txn_type in ["P2P", "COLLECT_REQ"] else "Groceries"

    row = {
        "amount": amount,
        "hour": hour,
        "day_of_week": 2,
        "is_odd_hour": is_odd_hour,
        "is_weekend": 0,
        "user_past_txn_count": 25,
        "user_avg_amount": user_avg_amount,
        "amount_to_avg_ratio": amount_to_avg_ratio,
        "is_new_payee": int(is_new_payee),
        "is_new_device": int(is_new_device),
        "mins_since_last_txn": mins_since_last_txn,
        "is_rapid_txn": is_rapid_txn,
        "is_high_round_amount": is_high_round_amount,
        "is_device_missing": 0,
        f"transaction_type_{txn_type}": 1,
        f"merchant_category_{merchant_category}": 1,
        f"upi_app_{upi_app}": 1,
        f"city_{city}": 1,
    }

    input_df = pd.DataFrame([row]).reindex(columns=model_features, fill_value=0)

    risk_score = float(model.predict_proba(input_df)[0, 1])
    decision = make_decision(risk_score)

    shap_vals = explainer.shap_values(input_df)
    vals = shap_vals[1][0] if isinstance(shap_vals, list) else shap_vals[0]
    impacts = pd.Series(vals, index=input_df.columns)
    top_drivers = impacts[impacts > 0].sort_values(ascending=False).head(3)
    reasons = [REASON_MAP.get(f, f"Unusual pattern in {f.replace('_', ' ')}") for f in top_drivers.index]

    st.divider()
    m1, m2 = st.columns(2)
    m1.metric("Fraud Risk Score", f"{risk_score:.2f} / 1.00")
    m2.metric("Decision Engine Outcome", decision.upper())

    if decision == "Allow":
        st.success("✅ **ALLOWED:** This transaction looks normal and has been approved.")
    elif decision == "Smart Hold":
        st.warning("⚠️ **SMART HOLD:** Transaction paused for OTP / 2-minute verification.")
        st.write("**Top Risk Reasons (SHAP):**")
        for r in reasons:
            st.write(f"- {r}")
    else:
        st.error("🚨 **BLOCKED:** High fraud risk detected. Transaction blocked to protect your account.")
        st.write("**Top Risk Reasons (SHAP):**")
        for r in reasons:
            st.write(f"- {r}")

    # Bottom Reset Button for Bank Analysts
    st.divider()
    st.button("🔄 New Form (Reset All Fields)", on_click=reset_form, use_container_width=True)