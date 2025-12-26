import streamlit as st
import numpy as np
import tensorflow as tf
import pickle   # ✅ ADDED

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Loan Approval Prediction",
    page_icon="🏦",
    layout="centered"
)

# ---------------- LOAD MODEL ----------------
@st.cache_resource
def load_model():
    return tf.keras.models.load_model("loan_approval.h5")

model = load_model()

# ---------------- LOAD SCALER ----------------
@st.cache_resource
def load_scaler():
    return pickle.load(open("scaler.pkl", "rb"))

scaler = load_scaler()

# ---------------- CUSTOM CSS ----------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Poppins', sans-serif;
}

body {
    background: linear-gradient(135deg, #1d2671, #c33764);
}

.main {
    background: transparent;
}

.glass {
    background: rgba(255,255,255,0.15);
    backdrop-filter: blur(14px);
    border-radius: 22px;
    padding: 30px;
    box-shadow: 0 8px 40px rgba(0,0,0,0.3);
    animation: fadeIn 1s ease-in-out;
    color: white;
}

@keyframes fadeIn {
    from {opacity: 0; transform: translateY(20px);}
    to {opacity: 1; transform: translateY(0);}
}

.title {
    text-align: center;
    font-size: 40px;
    font-weight: 700;
}

.subtitle {
    text-align: center;
    font-size: 15px;
    opacity: 0.9;
    margin-bottom: 30px;
}

.result-card {
    margin-top: 30px;
    padding: 25px;
    border-radius: 18px;
    text-align: center;
    font-size: 22px;
    font-weight: 600;
    animation: fadeIn 0.8s ease-in-out;
}

.approved {
    background: linear-gradient(135deg, #11998e, #38ef7d);
    color: #003b2f;
}

.rejected {
    background: linear-gradient(135deg, #cb2d3e, #ef473a);
    color: #3b0000;
}

.stButton > button {
    background: linear-gradient(90deg, #00c6ff, #0072ff);
    color: white;
    border-radius: 14px;
    font-size: 18px;
    padding: 12px 30px;
    border: none;
    transition: 0.3s ease;
}

.stButton > button:hover {
    transform: scale(1.05);
}
</style>
""", unsafe_allow_html=True)

# ---------------- SIDEBAR ----------------
st.sidebar.markdown("## 🚀 Loan Prediction App")
st.sidebar.markdown("---")
st.sidebar.write("👨‍💻 **Developer:** Parv Jain")
st.sidebar.write("AI / ML Enthusiast")

# ---------------- MAIN CARD ----------------
st.markdown('<div class="glass">', unsafe_allow_html=True)

st.markdown('<div class="title">🏦 Loan Approval Prediction</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">AI-powered loan eligibility check</div>', unsafe_allow_html=True)

# ---------------- INPUT FORM ----------------
col1, col2 = st.columns(2)

with col1:
    dependents = st.number_input("👨‍👩‍👧 Dependents", 0, 10)
    education = st.selectbox("🎓 Education", ["Graduate", "Not Graduate"])
    self_employed = st.selectbox("💼 Self Employed", ["Yes", "No"])
    income = st.number_input("💰 Annual Income", min_value=0)
    loan_amount = st.number_input("🏦 Loan Amount", min_value=0)
    loan_term = st.number_input("📆 Loan Term (months)", min_value=1)

with col2:
    cibil = st.number_input("📊 CIBIL Score", 300, 900)
    residential_assets = st.number_input("🏠 Residential Assets Value", min_value=0)
    commercial_assets = st.number_input("🏢 Commercial Assets Value", min_value=0)
    luxury_assets = st.number_input("💎 Luxury Assets Value", min_value=0)
    bank_assets = st.number_input("🏧 Bank Asset Value", min_value=0)

# ---------------- ENCODING ----------------
education_encoded = 1 if education == "Graduate" else 0
self_employed_encoded = 1 if self_employed == "Yes" else 0

input_data = np.array([[
    dependents,
    education_encoded,
    self_employed_encoded,
    income,
    loan_amount,
    loan_term,
    cibil,
    residential_assets,
    commercial_assets,
    luxury_assets,
    bank_assets
]])

# ---------------- PREDICTION ----------------
if st.button("🔮 Predict Loan Status"):

    # ✅ SCALE INPUT
    input_scaled = scaler.transform(input_data)

    prob = model.predict(input_scaled)[0][0]
    approval_percentage = int(prob * 100)

    st.markdown("### 📊 Approval Probability")
    st.progress(approval_percentage)

    # ✅ realistic threshold
    if prob >= 0.4:
        st.markdown(
            f'<div class="result-card approved">✅ Loan Approved<br>Probability: {approval_percentage}%</div>',
            unsafe_allow_html=True
        )
    else:
        st.markdown(
            f'<div class="result-card rejected">❌ Loan Rejected<br>Probability: {approval_percentage}%</div>',
            unsafe_allow_html=True
        )

st.markdown('</div>', unsafe_allow_html=True)
