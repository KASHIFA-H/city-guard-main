import pandas as pd
import joblib
from src.streetlight.preprocessing import preprocess_data

print("Loading model...")

# ---------------------------------------------------
# Load trained model
# ---------------------------------------------------
model = joblib.load("models/streetlight/streetlight_model.pkl")

print("Creating manual test sample...")

# ---------------------------------------------------
# Try a HIGH-RISK sample to test properly
# ---------------------------------------------------
sample_data = {
    "Age": 20,
    "Pole_Type": "Wood",
    "Lamp_Type": "Halogen",
    "Wattage": 300,
    "Height_of_Pole_m": 7,
    "Failure_Count_past_year": 10,
    "Last_Maintenance_Date": "2022-01-01",
    "Maintenance_Frequency_months": 12,
    "Maintenance_Type": "Corrective",
    "Complaint_Count_last_6_months": 8,
    "User_Reported_Severity_1to5": 5,
    "Time_Since_Last_Maintenance_days": 500,
    "Usage_hours_per_day": 16,
    "Area_Type": "Industrial"
}

# Convert to DataFrame
df = pd.DataFrame([sample_data])

print("Preprocessing test data...")
df = preprocess_data(df, training=False)

# ---------------------------------------------------
# Remove column if removed during training
# ---------------------------------------------------
if "Complaint_Count_last_6_months" in df.columns:
    df = df.drop(columns=["Complaint_Count_last_6_months"])

# ---------------------------------------------------
# 🔥 VERY IMPORTANT: Align features exactly with training
# ---------------------------------------------------
df = df[model.feature_names_in_]

print("Making prediction...")

prediction = model.predict(df)[0]
probability = model.predict_proba(df)[0][1]

print("\nPrediction Result")
print("------------------------")

if prediction == 1:
    print("⚠️ Likely to FAIL in next 30 days")
else:
    print("✅ Not likely to fail")

print(f"Failure Probability: {probability:.4f}")