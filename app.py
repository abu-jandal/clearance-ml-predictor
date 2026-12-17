import numpy as np
import pandas as pd
import streamlit as st

# Page setting
st.set_page_config(
    page_title="Clearance Request Predictor", page_icon="🎓", layout="centered"
)


# Sigmoid function (Logistic Regression ka core formula)
def sigmoid(z):
  return 1 / (1 + np.exp(-np.clip(z, -500, 500)))


# Pure NumPy Logistic Regression (80/20 Train-Test Split + Live Accuracy)
@st.cache_resource
def load_and_train_model():
  df = pd.read_csv("clearance_data.csv")
  X = df.drop("status", axis=1)
  y = df["status"].values.astype(float)

  X_encoded = pd.get_dummies(X, columns=["department"]).astype(float)
  columns = list(X_encoded.columns)
  X_b = np.c_[np.ones((len(y), 1)), X_encoded.values]

  # 80% train, 20% test
  rng = np.random.default_rng(42)
  idx = rng.permutation(len(y))
  split = int(0.8 * len(y))
  tr, te = idx[:split], idx[split:]

  weights = np.zeros(X_b.shape[1])
  lr = 0.1
  for _ in range(3000):
    preds = sigmoid(X_b[tr] @ weights)
    gradient = (X_b[tr].T @ (preds - y[tr])) / len(tr)
    weights -= lr * gradient

  test_pred = (sigmoid(X_b[te] @ weights) >= 0.5).astype(float)
  accuracy = (test_pred == y[te]).mean() * 100
  return weights, columns, accuracy


weights, model_columns, accuracy = load_and_train_model()

st.title("🎓 Smart University Clearance Predictor")
st.write(
    "Yeh ML model (**Logistic Regression**) aapki application history ko dekh"
    " kar predict karta hai ke request **Approve** hone ka chance hai ya"
    " **Reject** hone ka."
)
st.caption(f"Model accuracy (test data): {accuracy:.1f}%")

st.divider()

# User Inputs
col1, col2 = st.columns(2)

with col1:
  department = st.selectbox(
      "Department select karein",
      ["Library", "Accounts", "Hostel", "Department", "Sports"],
  )
  submission_month = st.slider(
      "Submission Month (1 = Jan, 12 = Dec)", 1, 12, 12
  )

with col2:
  previous_rejections = st.number_input(
      "Previous Rejections", min_value=0, max_value=5, value=0
  )
  info_required_count = st.number_input(
      "Info Required Count (Staff queries)", min_value=0, max_value=5, value=0
  )

st.divider()

# Predict Button
if st.button("Predict Status", type="primary", use_container_width=True):
  input_data = pd.DataFrame({
      "previous_rejections": [previous_rejections],
      "info_required_count": [info_required_count],
      "submission_month": [submission_month],
      "department": [department],
  })

  input_encoded = pd.get_dummies(input_data, columns=["department"]).astype(
      float
  )
  input_encoded = input_encoded.reindex(columns=model_columns, fill_value=0.0)

  X_new = np.c_[np.ones((1, 1)), input_encoded.values]
  approve_prob = float(sigmoid(X_new @ weights)[0]) * 100
  reject_prob = 100.0 - approve_prob
  prediction = 1 if approve_prob >= 50 else 0

  if prediction == 1:
    st.success(f"### Prediction: **APPROVED** ({approve_prob:.1f}% chance)")
    st.progress(int(approve_prob))
  else:
    st.error(
        f"### Prediction: **REJECTED / HIGH RISK** ({reject_prob:.1f}% chance)"
    )
    st.progress(int(reject_prob))

  st.caption(
      f"Approve probability: {approve_prob:.1f}% | Reject probability:"
      f" {reject_prob:.1f}%"
  )
