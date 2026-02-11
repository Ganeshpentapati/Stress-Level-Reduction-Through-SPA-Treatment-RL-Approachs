import streamlit as st
import numpy as np
import joblib
import os


# --------------------------------------------------
# Load Models
# --------------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

stress_model = joblib.load(
    os.path.join(BASE_DIR, "stress_prediction_model.pkl")
)

# Load RL learned Q-values
q_values = joblib.load(
    os.path.join(BASE_DIR, "rl_q_values.pkl")
)

# --------------------------------------------------
# Constants
# --------------------------------------------------
TREATMENTS = {
    0: "Swedish Massage",
    1: "Deep Tissue Massage",
    2: "Aromatherapy",
    3: "Hot Stone Therapy",
    4: "Reflexology",
    5: "Meditation Session"
}

ALPHA = 0.7  # physiological weight
BETA = 0.3   # feedback weight


# --------------------------------------------------
# Helper Functions
# --------------------------------------------------
def normalize_feedback(feedback_rating):
    mapping = {
        1: -1.0,
        2: -0.5,
        3:  0.0,
        4:  0.5,
        5:  1.0
    }
    return mapping.get(feedback_rating, 0.0)



def update_q_values(q_values, action, reward, alpha=0.1):
    """
    Updates RL Q-values using feedback-augmented reward
    """
    q_values[action] += alpha * (reward - q_values[action])
    return q_values

# --------------------------------------------------
# Streamlit UI
# --------------------------------------------------
st.set_page_config(
    page_title="OneSpa Stress Optimization System",
    layout="centered"
)

st.title("🧘 OneSpa Stress Optimization System")
st.subheader("AI-powered stress prediction & spa treatment recommendation")

st.markdown("---")

# --------------------------------------------------
# Input Section
# --------------------------------------------------
st.header("📋 Enter Customer Physiological Data")

mean_rri = st.slider("Mean RRI", 0.0, 1.0, 0.5)
std_rri = st.slider("STD RRI", 0.0, 1.0, 0.5)
min_rri = st.slider("Min RRI", 0.0, 1.0, 0.5)
max_rri = st.slider("Max RRI", 0.0, 1.0, 0.5)
rmssd = st.slider("RMSSD", 0.0, 1.0, 0.5)
cv_rri = st.slider("CV RRI", 0.0, 1.0, 0.5)
stress_index = st.slider("Stress Index", 0.0, 1.0, 0.5)
heart_rate = st.slider("Heart Rate", 0.0, 1.0, 0.5)
skin_conductance = st.slider("Skin Conductance", 0.0, 1.0, 0.5)

input_data = np.array([
    mean_rri,
    std_rri,
    min_rri,
    max_rri,
    rmssd,
    cv_rri,
    stress_index,
    heart_rate,
    skin_conductance
]).reshape(1, -1)

st.markdown("---")

# --------------------------------------------------
# Prediction & Recommendation
# --------------------------------------------------
if st.button("🔍 Predict Stress & Recommend Treatment"):

    predicted_stress = stress_model.predict(input_data)[0]
    best_action = int(np.argmax(q_values))


    st.success(f"🔴 Predicted Stress Level: **{predicted_stress:.2f} / 100**")
    st.success(f"💆 Recommended Treatment: **{TREATMENTS[best_action]}**")
    st.info(
    f"📉 Expected Stress Reduction: **{q_values[best_action]:.2f}**"
    )


    st.session_state["last_action"] = best_action
    st.session_state["initial_stress"] = predicted_stress

# --------------------------------------------------
# Feedback Section
# --------------------------------------------------
if "last_action" in st.session_state:

    st.markdown("---")
    st.header("📝 Provide Feedback (Optional)")

    feedback = st.slider(
        "How relaxed do you feel after the treatment?",
        min_value=1,
        max_value=5,
        value=3,
        help="1 = Very Bad, 5 = Excellent"
    )

    if st.button("✅ Submit Feedback"):

        feedback_score = normalize_feedback(feedback)

        physiological_reward = st.session_state["initial_stress"] * 0.1
        reward = (
            ALPHA * physiological_reward
            + BETA * feedback_score
        )

        q_values = update_q_values(
            q_values,
            st.session_state["last_action"],
            reward
            )
            
        joblib.dump(
            q_values,
            os.path.join(BASE_DIR, "rl_q_values.pkl")
        )


        st.success("🎉 Thank you! Your feedback has improved future recommendations.")

        st.markdown(
            f"""
            **Reward Breakdown**
            - Physiological Component: `{ALPHA * physiological_reward:.2f}`
            - Feedback Component: `{BETA * feedback_score:.2f}`
            - **Total Reward:** `{reward:.2f}`
            """
        )
