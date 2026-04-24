import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

# Load data
data = pd.read_csv("data.csv")

# Features
X = data[["hours_used", "app_switches", "late_night", "continuous_usage"]]

# Target
y = data["addiction"]

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Train model
model = DecisionTreeClassifier()
model.fit(X_train, y_train)

# Accuracy
accuracy = model.score(X_test, y_test)

print("Model Accuracy:", accuracy)
# --- User Input ---
print("\nEnter your usage details:")

hours_used = float(input("Hours used per day: "))
app_switches = int(input("App switches: "))
late_night = int(input("Late night usage (1=yes, 0=no): "))
continuous_usage = float(input("Continuous usage (minutes): "))

# Prediction
result = model.predict([[hours_used, app_switches, late_night, continuous_usage]])

# Output
if result[0] == 1:
    print("⚠️ High Addiction Detected")
else:
    print("✅ Normal Usage")
    # Suggestions
print("\n--- Suggestions ---")

if hours_used > 4:
    print("- Reduce daily screen time")

if continuous_usage > 60:
    print("- Take breaks every 30-40 minutes")

if late_night == 1:
    print("- Avoid late night usage for better sleep")

if app_switches > 20:
    print("- Try to focus on one task, reduce app switching")

if result[0] == 0:
    print("- Good job! Maintain your current habits")