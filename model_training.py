import pandas as pd
import joblib
import os
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score,
    mean_absolute_error, mean_squared_error, r2_score,
    confusion_matrix
)

from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier
from sklearn.ensemble import RandomForestRegressor

# Ensure models folder exists
os.makedirs("models", exist_ok=True)

# Load dataset
df = pd.read_csv("cleaned_data/bookings_features.csv")

# Drop irrelevant identifiers
id_cols = ['booking_id', 'customer_id', 'driver_id']
df = df.drop(columns=[col for col in id_cols if col in df.columns], errors='ignore')

# Encode categorical features and save encoders
categorical_cols = df.select_dtypes(include=['object', 'string']).columns
encoders = {}
for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col].astype(str))
    encoders[col] = le

# Save encoders for Streamlit app
joblib.dump(encoders, "models/encoders.pkl")

print("Columns available:", df.columns.tolist())

# -----------------------------
# 1️⃣ Classification: booking_status with SMOTE + XGBoost
# -----------------------------
cls_features = [
    'day_of_week', 'is_weekend', 'hour_of_day',
    'city', 'pickup_location', 'drop_location',
    'vehicle_type', 'ride_distance_km',
    'estimated_ride_time_min', 'traffic_level',
    'weather_condition', 'surge_multiplier'
]

df_cls = df[cls_features + ['booking_status']]

X_cls = df_cls.drop(columns=['booking_status'])
y_cls = df_cls['booking_status']

# Balance classes with SMOTE
X_res, y_res = SMOTE(random_state=42).fit_resample(X_cls, y_cls)

X_train, X_test, y_train, y_test = train_test_split(X_res, y_res, test_size=0.2, random_state=42)

clf = XGBClassifier(
    n_estimators=300,
    learning_rate=0.1,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    use_label_encoder=False,
    eval_metric="logloss"
)

clf.fit(X_train, y_train)
y_pred_cls = clf.predict(X_test)

print("\nClassification Results (SMOTE + XGBoost):")
print("Accuracy:", accuracy_score(y_test, y_pred_cls))
print("F1 Score:", f1_score(y_test, y_pred_cls, average='macro'))
print("AUC:", roc_auc_score(pd.get_dummies(y_test), pd.get_dummies(y_pred_cls)))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred_cls)
plt.figure(figsize=(6,4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=clf.classes_, yticklabels=clf.classes_)
plt.title("Confusion Matrix - Booking Status")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

joblib.dump(clf, "models/ride_outcome_model.pkl")

# -----------------------------
# 2️⃣ Regression: fare with RandomForest
# -----------------------------
reg_features = [
    'ride_distance_km', 'estimated_ride_time_min',
    'actual_ride_time_min', 'traffic_level',
    'weather_condition', 'base_fare',
    'surge_multiplier', 'fare_per_km',
    'fare_per_min', 'rush_hour_flag',
    'long_distance_flag', 'location_pair'
]

df_reg = df[reg_features + ['fare']]

X_reg = df_reg.drop(columns=['fare'])
y_reg = df_reg['fare']

Xr_train, Xr_test, yr_train, yr_test = train_test_split(X_reg, y_reg, test_size=0.2, random_state=42)

reg = RandomForestRegressor(n_estimators=200, max_depth=None, random_state=42)
reg.fit(Xr_train, yr_train)
yr_pred = reg.predict(Xr_test)

print("\nRegression Results:")
print("RMSE:", np.sqrt(mean_squared_error(yr_test, yr_pred)))
print("MAE:", mean_absolute_error(yr_test, yr_pred))
print("R²:", r2_score(yr_test, yr_pred))

joblib.dump(reg, "models/fare_prediction_model.pkl")
