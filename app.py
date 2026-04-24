import streamlit as st
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt

# Page config
st.set_page_config(page_title="AI Addiction Detector", layout="centered")

# Title
st.title("📱 AI-Based Digital Addiction Detection System")
st.markdown("### Analyze user behavior using Machine Learning")

# Load data
data = pd.read_csv("data.csv")

X = data[["hours_used", "app_switches", "late_night", "continuous_usage"]]
y = data["addiction"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Train models
dt_model = DecisionTreeClassifier()
lr_model = LogisticRegression()

dt_model.fit(X_train, y_train)
lr_model.fit(X_train, y_train)

# Accuracy comparison
dt_acc = accuracy_score(y_test, dt_model.predict(X_test))
lr_acc = accuracy_score(y_test, lr_model.predict(X_test))

st.subheader("📊 Model Comparison")
st.write(f"Decision Tree Accuracy: {round(dt_acc*100, 2)}%")
st.write(f"Logistic Regression Accuracy: {round(lr_acc*100, 2)}%")

# Choose best model
model = dt_model if dt_acc > lr_acc else lr_model

st.divider()

# Inputs
hours_used = st.slider("Hours used per day", 0, 10)
app_switches = st.slider("App switches per day", 0, 50)
late_night = st.selectbox("Late night usage (after 11PM)", [0, 1])
continuous_usage = st.slider("Continuous usage (minutes)", 0, 120)

st.divider()

# Prediction
if st.button("🔍 Analyze Now"):

    result = model.predict([[hours_used, app_switches, late_night, continuous_usage]])

    if result[0] == 1:
        st.error("⚠️ High Addiction Detected")
    else:
        st.success("✅ Normal Usage")

    # Addiction Score
    score = (hours_used/10 + app_switches/50 + continuous_usage/120 + late_night)/4
    st.write(f"📈 Addiction Score: {round(score*100, 2)}%")

    # Suggestions
    st.subheader("💡 Suggestions")

    if hours_used > 4:
        st.write("- Reduce daily screen time")
    if continuous_usage > 60:
        st.write("- Take breaks every 30–40 minutes")
    if late_night == 1:
        st.write("- Avoid late night usage")
    if app_switches > 20:
        st.write("- Focus on one task")

    if result[0] == 0:
        st.write("- Great! Maintain your habits 👏")

    # Graph
    st.subheader("📊 Usage Visualization")

    chart_data = pd.DataFrame({
        "Metric": ["Hours", "Switches", "Continuous"],
        "Value": [hours_used, app_switches, continuous_usage]
    })

    st.bar_chart(chart_data.set_index("Metric"))

# Footer
st.markdown("---")
st.write("Developed by Ashok | AIML Major Project")