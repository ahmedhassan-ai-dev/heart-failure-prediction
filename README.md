❤️ Heart Failure Prediction Project

📊 Data Preprocessing
 - Age values were adjusted (rounded + converted to int).
 - Renamed column DEATH_EVENT → death_event.
 - Added new features such as:
    platelets_creatinine_ratio
    age_ef_ratio
    sodium_creatinine_ratio
    Risk factor (combination of diabetes + smoking + anaemia + high_blood_pressure)

🤖 Model
 - Algorithm: RandomForestClassifier
 - Handling imbalance: SMOTE
 - Outlier removal: Z-score (threshold = 3)

📈 Results
 - Train Accuracy: ~99%
 - Test Accuracy: ~93%

Confusion Matrix
![Confusion Matrix](assets/confusion_matrix.png)

ROC Curve
![ROC Curve](assets/roc_curve.png)

Feature Importance
![Feature Importance](assets/feature_importance.png)

⚠️ Obstacles & Challenges
 - Data imbalance → solved using SMOTE.
 - Outliers → handled using Z-score.
 - Limited dataset size.

🚀 Future Work
 - Try stronger algorithms like XGBoost, LightGBM.
 - Hyperparameter optimization.
 - Add a user interface (Gradio/Streamlit).
 - Deploy the project on HuggingFace.
