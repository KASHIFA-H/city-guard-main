import pandas as pd
import joblib
from .preprocessing import preprocess_road_data


# -----------------------------
# 1. Create Mock Road Data
# -----------------------------
mock_data = pd.DataFrame([{
    "road_age_years": 40,
    "road_length_km": 10,
    "avg_daily_vehicles": 20000,
    "total_complaints": 300,
    "recent_complaints_6months": 120,
    "complaint_severity_avg": 5,
    "Months_Since_Last_Inspection": 90,   # VERY IMPORTANT 🔥

    "zone": "Urban",
    "road_type": "Highway",
    "road_material": "Asphalt",
    "traffic_load": "High",
    "rainfall_level": "High",
    "water_logging_frequency": "Frequent",
    "maintenance_frequency": "Rare",
    "maintenance_quality": "Poor",
    "reported_issues": "Cracks",
    "current_condition": "Average"

}])


# -----------------------------
# 2. Save Temporary CSV
# -----------------------------
temp_path = r"datasets\road\mock_test.csv"
mock_data.to_csv(temp_path, index=False)


# -----------------------------
# 3. Preprocess Mock Data
# IMPORTANT: train=False
# -----------------------------
X_mock, _ = preprocess_road_data(temp_path, train=False)

print("Preprocessing completed successfully ✅")
print("Mock data preprocessed ✅")

print("\nEncoded Features Sent To Model:")
print(X_mock.head())
print([col for col in X_mock.columns if "current_condition" in col])
print("Feature shape:", X_mock.shape)


# -----------------------------
# 4. Load Model
# -----------------------------
model = joblib.load(r"models\road\road_random_forest.pkl")
print("Model Classes:", model.classes_)
print("Model loaded ✅")


# -----------------------------
# 5. Align Columns With Training
# -----------------------------
model_features = model.feature_names_in_

# Add missing columns
for col in model_features:
    if col not in X_mock.columns:
        X_mock[col] = 0

# Keep only trained columns and correct order
X_mock = X_mock[model_features]

print("Columns aligned with training model ✅")


# -----------------------------
# 6. Predict
# -----------------------------
prediction = model.predict(X_mock)[0]

proba = model.predict_proba(X_mock)
print("Full Probability Array:", proba)

failure_probability = proba[0][1]

print("\nPrediction Result")
print("-----------------------------")

if prediction == "Yes":
    print("⚠ Road is likely to FAIL within 6 months")
else:
    print("✅ Road is NOT likely to fail")

print(f"Failure Probability: {failure_probability:.2%}")