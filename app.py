import gradio as gr
import pandas as pd
import numpy as np
from sklearn.tree import DecisionTreeClassifier

# Generate synthetic dataset
np.random.seed(42)

data = []

for _ in range(200):
    q = np.random.randint(0, 2, 10)
    score = sum(q)

    if score >= 7:
        label = "High"
    elif score >= 4:
        label = "Mild"
    else:
        label = "None"

    data.append(list(q) + [label])

feature_columns = [
    "sad","hopeless","lost_interest","no_enjoyment",
    "tired","low_energy","sleep_problem","burnout",
    "loss_appetite","overeating","depression_level"
]

df = pd.DataFrame(data, columns=feature_columns)

# Train model
X = df.drop("depression_level", axis=1)
y = df["depression_level"]

model = DecisionTreeClassifier(max_depth=5)
model.fit(X, y)

questions = [
    "Do you feel sad most of the day?",
    "Do you feel hopeless about the future?",
    "Have you lost interest in activities?",
    "Do hobbies no longer feel enjoyable?",
    "Do you feel tired frequently?",
    "Do you lack energy for daily tasks?",
    "Are you having sleep problems?",
    "Do you feel mentally burned out?",
    "Have you lost appetite recently?",
    "Are you overeating more than usual?"
]

def predict_depression(*answers):
    if any(answer is None for answer in answers):
        return "### ⚠️ Please answer all questions before prediction."

    input_df = pd.DataFrame([answers], columns=X.columns)
    prediction = model.predict(input_df)[0]
    confidence = float(np.max(model.predict_proba(input_df)))

    advice = {
        "None": "Current responses indicate low depression risk.",
        "Mild": "Current responses suggest mild depressive indicators. Monitoring and support are recommended.",
        "High": "Current responses indicate high depressive indicators. Please consider professional mental health support."
    }

    return (
        f"### Predicted Depression Level: **{prediction}**\n"
        f"**Model confidence:** {confidence * 100:.1f}%\n\n"
        f"**Interpretation:** {advice[prediction]}\n\n"
        "_Note: This prototype is for educational use only and is not a clinical diagnosis._"
    )

with gr.Blocks(
    title="Depression Detection CDSS",
    theme=gr.themes.Soft(primary_hue="blue", secondary_hue="cyan"),
    css=".gradio-container {max-width: 950px !important;} .result-box {border-radius: 12px; padding: 8px;}"
) as demo:
    gr.Markdown(
        """
        # AI-Based Clinical Decision Support System (CDSS)
        ### Depression Risk Screening Prototype
        Answer all questions using **0 (No)** or **1 (Yes)** to get a model prediction.
        """
    )

    input_components = []
    with gr.Row():
        with gr.Column():
            for question in questions[:5]:
                input_components.append(gr.Radio([0, 1], label=question, info="0 = No, 1 = Yes"))
        with gr.Column():
            for question in questions[5:]:
                input_components.append(gr.Radio([0, 1], label=question, info="0 = No, 1 = Yes"))

    with gr.Row():
        submit_btn = gr.Button("Predict Depression Level", variant="primary")
        clear_btn = gr.Button("Clear Inputs")

    result_output = gr.Markdown(elem_classes=["result-box"])

    submit_btn.click(
        fn=predict_depression,
        inputs=input_components,
        outputs=result_output
    )
    clear_btn.click(
        fn=lambda: [None] * len(input_components) + [""],
        inputs=[],
        outputs=input_components + [result_output]
    )

demo.launch()
