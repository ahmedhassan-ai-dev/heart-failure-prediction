import gradio as gr
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Load model
model = joblib.load("models/heart_model.pkl")

FEATURES = [
    'age', 'anaemia', 'creatinine_phosphokinase', 'diabetes',
    'ejection_fraction', 'high_blood_pressure', 'platelets',
    'serum_creatinine', 'serum_sodium', 'sex', 'smoking', 'time'
]

def predict_heart_failure(
    age, sex, anaemia, diabetes, high_blood_pressure, smoking,
    creatinine_phosphokinase, ejection_fraction, platelets,
    serum_creatinine, serum_sodium, follow_up_time
):
    # Map Radio inputs to 0/1
    sex = 1 if sex == "Male" else 0
    anaemia = 1 if anaemia == "Yes" else 0
    diabetes = 1 if diabetes == "Yes" else 0
    high_blood_pressure = 1 if high_blood_pressure == "Yes" else 0
    smoking = 1 if smoking == "Yes" else 0

    # Create input DataFrame
    input_data = pd.DataFrame([[
        age, anaemia, creatinine_phosphokinase, diabetes,
        ejection_fraction, high_blood_pressure, platelets,
        serum_creatinine, serum_sodium, sex, smoking, follow_up_time
    ]], columns=FEATURES)

    # Feature Engineering
    input_data['platelets_creatinine_ratio'] = input_data['platelets'] / input_data['serum_creatinine']
    input_data['age_ef_ratio'] = input_data['age'] / input_data['ejection_fraction']
    input_data['sodium_creatinine_ratio'] = input_data['serum_sodium'] / input_data['serum_creatinine']

    cpk_median = 582.0
    creatinine_median = 1.1

    input_data['high_CPK'] = (input_data['creatinine_phosphokinase'] > cpk_median).astype(int)
    input_data['high_creatinine'] = (input_data['serum_creatinine'] > creatinine_median).astype(int)

    input_data['risk_factor'] = (
        input_data['diabetes'] +
        input_data['high_blood_pressure'] +
        input_data['anaemia'] +
        input_data['smoking']
    )

    # Predict
    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0]
    low_risk_prob = probability[0]  # Class 0: Low Risk
    high_risk_prob = probability[1]  # Class 1: High Risk

    # Format result text
    result = "🛑 High Risk of Death" if prediction == 1 else "✅ Low Risk of Death"
    confidence = max(probability) * 100

    # Create bar chart
    fig, ax = plt.subplots(figsize=(6, 3))
    labels = ['Low Risk', 'High Risk']
    colors = ['#8A2BE2', '#BA55D3']  # Blue-Violet & Medium Slate Blue
    ax.bar(labels, [low_risk_prob, high_risk_prob], color=colors, edgecolor='black', alpha=0.8)
    ax.set_ylabel('Probability')
    ax.set_title('Heart Failure Risk', fontsize=14, fontweight='bold')
    ax.set_ylim(0, 1)

    # Add values on bars
    for i, v in enumerate([low_risk_prob, high_risk_prob]):
        ax.text(i, v + 0.01, f'{v:.2f}', ha='center', va='bottom', fontsize=10)

    # Remove top and right spines
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(axis='y', alpha=0.3, linestyle='--')

    plt.tight_layout()

    return (
        f"{result} (Confidence: {confidence:.2f}%)",
        fig
    )

# Create custom theme with violet colors
violet_theme = gr.themes.Base(
    primary_hue=gr.themes.Color(c50="#f5f0ff", c100="#e0d0ff", c200="#c0a0ff", c300="#a070ff", c400="#9050ff", c500="#8A2BE2", c600="#7020c0", c700="#5010a0", c800="#300080", c900="#100040", c950="#050020"),
    secondary_hue=gr.themes.Color(c50="#faf5ff", c100="#f0e0ff", c200="#e0c0ff", c300="#d0a0ff", c400="#c080ff", c500="#BA55D3", c600="#a040c0", c700="#8030a0", c800="#602080", c900="#401060", c950="#200030"),
).set(
    button_primary_background_fill='#8A2BE2',
    button_primary_background_fill_hover='#7020c0',
    button_primary_text_color='white',
    slider_color='#BA55D3',
    slider_color_dark='#9050ff'
)

# Gradio Interface
demo = gr.Interface(
    fn=predict_heart_failure,
    inputs=[
        gr.Slider(20, 100, value=50, step=1, label="Age (years)"),
        gr.Radio(["Male", "Female"], value="Male", label="Sex"),
        gr.Radio(["Yes", "No"], value="No", label="Anaemia"),
        gr.Radio(["Yes", "No"], value="No", label="Diabetes"),
        gr.Radio(["Yes", "No"], value="No", label="High Blood Pressure"),
        gr.Radio(["Yes", "No"], value="No", label="Smoking"),
        gr.Slider(20, 8000, value=250, step=10, label="Creatinine Phosphokinase (CPK)"),
        gr.Slider(10, 80, value=40, step=1, label="Ejection Fraction (%)"),
        gr.Slider(50000, 800000, value=250000, step=1000, label="Platelets"),
        gr.Slider(0.1, 10.0, value=1.0, step=0.1, label="Serum Creatinine"),
        gr.Slider(110, 150, value=140, step=1, label="Serum Sodium"),
        gr.Slider(1, 300, value=100, step=1, label="Follow-up Time (days)"),
    ],
    outputs=[
        gr.Textbox(label="Prediction Result"),
        gr.Plot(label="Risk Probability Chart")
    ],
    title="🫀 Heart Failure Risk Prediction",
    description="""
    Enter patient data to predict risk of death due to heart failure.
    Model trained on real clinical records.
    """,
    examples=[
        [70, "Male", "Yes", "No", "Yes", "No", 582, 20, 260000, 1.9, 130, 100],
        [55, "Female", "No", "Yes", "No", "Yes", 400, 45, 300000, 1.0, 140, 150],
    ],
    theme=violet_theme,
    allow_flagging="never"
)

if __name__ == "__main__":
    demo.launch()