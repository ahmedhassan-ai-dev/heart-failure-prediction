import numpy as np
import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from scipy import stats

# 1. Load saved pipeline
model_pipeline = joblib.load("../models/heart_model.pkl")
print(" Model pipeline loaded successfully!")

# 2. Load new data
df = pd.read_csv(r"C:\Users\KimoStore\Desktop\Ai_camp\NTI-Machine learning\Project\Heart Failure Prediction\heart_failure_clinical_records_dataset.csv")
df['age'] = df['age'].round().astype(int)
df = df.rename(columns={"DEATH_EVENT": "death_event"})

# Feature engineering
df['platelets_creatinine_ratio'] = df['platelets'] / df['serum_creatinine']
df['age_ef_ratio'] = df['age'] / df['ejection_fraction']
df['sodium_creatinine_ratio'] = df['serum_sodium'] / df['serum_creatinine']
df['high_CPK'] = (df['creatinine_phosphokinase'] > df['creatinine_phosphokinase'].median()).astype(int)
df['high_creatinine'] = (df['serum_creatinine'] > df['serum_creatinine'].median()).astype(int)
df['risk_factor'] = df['diabetes'] + df['high_blood_pressure'] + df['anaemia'] + df['smoking']

X = df.drop("death_event", axis=1)
y = df["death_event"]

# 3. Remove outliers (Z-score threshold = 3)
z_scores = np.abs(stats.zscore(X))
mask = (z_scores < 3).all(axis=1)
X = X[mask]
y = y.loc[X.index]

# 4. Train-test split
x_train, x_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 5. Predict
y_pred = model_pipeline.predict(x_test)

# 6. Evaluate
print(" Accuracy:", accuracy_score(y_test, y_pred))
print("\n Classification Report:\n", classification_report(y_test, y_pred))
