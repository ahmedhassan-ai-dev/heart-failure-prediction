import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from imblearn.over_sampling import SMOTE
from sklearn.pipeline import Pipeline
import joblib


df = pd.read_csv(r"C:\Users\KimoStore\Desktop\Ai_camp\NTI-Machine learning\Project\Heart Failure Prediction\heart_failure_clinical_records_dataset.csv")


df['age'] = df['age'].round().astype(int)


df = df.rename(columns={"DEATH_EVENT": "death_event"})


df['platelets_creatinine_ratio'] = df['platelets'] / df['serum_creatinine']
df['age_ef_ratio'] = df['age'] / df['ejection_fraction']
df['sodium_creatinine_ratio'] = df['serum_sodium'] / df['serum_creatinine']

df['high_CPK'] = (df['creatinine_phosphokinase'] > df['creatinine_phosphokinase'].median()).astype(int)
df['high_creatinine'] = (df['serum_creatinine'] > df['serum_creatinine'].median()).astype(int)

df['risk_factor'] = df['diabetes'] + df['high_blood_pressure'] + df['anaemia'] + df['smoking']


X = df.drop("death_event", axis=1)
y = df["death_event"]




z_scores = np.abs(stats.zscore(X))
mask = (z_scores < 3).all(axis=1)
X = X[mask]
y = y.loc[X.index]


x_train, x_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)



smote = SMOTE(random_state=42)
x_train_res, y_train_res = smote.fit_resample(x_train, y_train)


model_pipeline = Pipeline([
    ("rf", RandomForestClassifier(n_estimators=100, random_state=42))
])


model_pipeline.fit(x_train_res, y_train_res)



train_acc = accuracy_score(y_train_res, model_pipeline.predict(x_train_res))
test_acc = accuracy_score(y_test, model_pipeline.predict(x_test))

print(f" Train Accuracy: {train_acc:.3f}")
print(f" Test Accuracy: {test_acc:.3f}")
print("\nClassification Report (Test):")
print(classification_report(y_test, model_pipeline.predict(x_test)))


joblib.dump(model_pipeline, "../models/heart_model.pkl")
print(" Model saved successfully in ../models/heart_model.pkl")