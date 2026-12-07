import pickle
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Loan Approval & Lender Routing", page_icon="💳", layout="centered")

@st.cache_resource
def load_model():
    with open("my_model.pkl", "rb") as f:
        return pickle.load(f)

model = load_model()

st.title("💳 Loan Approval & Lender Routing App")
st.write("Enter applicant information below to predict loan approval probability and identify the best lender match.")

col1, col2 = st.columns(2)

with col1:
    fico_score = st.number_input("FICO Score", min_value=300, max_value=850, value=680, step=5)
    monthly_income = st.number_input("Monthly Gross Income ($)", min_value=0, max_value=50000, value=5000, step=250)
    monthly_housing = st.number_input("Monthly Housing Payment ($)", min_value=0, max_value=20000, value=1400, step=100)
    requested_amount = st.number_input("Requested Loan Amount ($)", min_value=500, max_value=100000, value=15000, step=500)

with col2:
    lender = st.selectbox("Selected Lender", ["A", "B", "C"])
    reason = st.selectbox(
        "Loan Reason",
        ["debt_consolidation", "home_improvement", "major_purchase", "credit_card", "other"]
    )
    employment_status = st.selectbox(
        "Employment Status",
        ["full_time", "part_time", "unemployed"]
    )
    employment_sector = st.selectbox(
        "Employment Sector",
        [
            "Unknown", "financials", "health_care", "industrials",
            "information_technology", "consumer_discretionary", "consumer_staples",
            "energy", "materials", "real_estate", "utilities", "communication_services"
        ]
    )
    bankrupt_or_foreclose = st.selectbox("Ever Bankrupt or Foreclosed?", ["No", "Yes"])

def build_feature_row(selected_lender):
    raw_input = pd.DataFrame([{
        "Requested_Loan_Amount": requested_amount,
        "FICO_score": fico_score,
        "Monthly_Gross_Income": monthly_income,
        "Monthly_Housing_Payment": monthly_housing,
        "Ever_Bankrupt_or_Foreclose": 1 if bankrupt_or_foreclose == "Yes" else 0,
        "Reason": reason,
        "Employment_Status": employment_status,
        "Employment_Sector": employment_sector,
        "Lender": selected_lender,
    }])

    encoded = pd.get_dummies(raw_input)

    if hasattr(model, "feature_names_in_"):
        encoded = encoded.reindex(columns=model.feature_names_in_, fill_value=0)

    return encoded

if st.button("Predict Approval", type="primary"):
    X_input = build_feature_row(lender)
    approval_prob = float(model.predict_proba(X_input)[0][1])

    st.subheader(f"Results for Lender {lender}")
    st.metric("Estimated Approval Probability", f"{approval_prob * 100:.1f}%")

    if approval_prob >= 0.50:
        st.success("✅ **Likely Approved** (exceeds 50% decision threshold)")
    elif approval_prob >= 0.20:
        st.warning("⚠️ **Borderline / Moderate Odds** (above 20% base-rate threshold, below 50% strict cutoff)")
    else:
        st.error("❌ **Likely Denied** (below 20% approval threshold)")

    st.markdown("---")
    st.subheader("Cross-Lender Approval Comparison")
    lender_probs = {}
    for l_opt in ["A", "B", "C"]:
        prob_l = float(model.predict_proba(build_feature_row(l_opt))[0][1])
        lender_probs[f"Lender {l_opt}"] = round(prob_l * 100, 1)

    comp_df = pd.DataFrame({
        "Lender": list(lender_probs.keys()),
        "Approval Probability (%)": list(lender_probs.values())
    })
    st.dataframe(comp_df, use_container_width=True, hide_index=True)
    best_lender = max(lender_probs, key=lender_probs.get)
    st.info(f"💡 Highest approval likelihood for this applicant is **{best_lender}** ({lender_probs[best_lender]:.1f}%).")
