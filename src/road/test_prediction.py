import pandas as pd
import joblib
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from .preprocessing import preprocess_road_data


# -----------------------------
# 1. Load & Preprocess Test Dataset
# -----------------------------
test_data_path = r"datasets\road\cityguard_roads_test.csv"

X_test, y_test = preprocess_road_data(test_data_path, train=True)

print("\nTest Dataset Loaded Successfully ✅")
print("Total Test Samples:", len(X_test))


# -----------------------------
# 2. Load Saved Model
# -----------------------------
model_path = r"models\road\road_random_forest.pkl"
model = joblib.load(model_path)

print("Model loaded successfully ✅")


# -----------------------------
# 3. Make Predictions
# -----------------------------
y_pred = model.predict(X_test)

print("Predictions completed ✅")


# -----------------------------
# 4. Evaluate Model
# -----------------------------
accuracy = accuracy_score(y_test, y_pred)

print("\nTest Evaluation")
print("-" * 40)
print(f"Test Accuracy: {accuracy:.6f}")

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))


# -----------------------------
# 5. Show Sample Predictions
# -----------------------------
results = pd.DataFrame({
    "Actual": y_test,
    "Predicted": y_pred
})

print("\nSample Predictions:")
print(results.head(10))