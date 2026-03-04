import gradio as gr
import pandas as pd
import numpy as np
from sklearn.tree import DecisionTreeClassifier

# Generate dummy dataset
np.random.seed(42)

data = []

for i in range(200):
    q = np.random.randint(0, 2, 10)
    score = sum(q)

    if score >= 7:
        label = "High"
    elif score >= 4:
        label = "Mild"
    else:
        label = "None"

    row = list(q) + [label]
    data.append(row)

columns = [
    "sad","hopeless","lost_interest","no_enjoyment",
    "tired","low_energy","sleep_problem","burnout",
    "loss_appetite","overeating","depression_level"
]

df = pd.DataFrame(data, columns=columns)

# Train model
X = df.drop("depression_level", axis=1)
y = df["depression_level"]

model = DecisionTreeClassifier(max_depth=5)
model.fit(X, y)

# Prediction function
def predict(q1,q2,q3,q4,q5,q6,q7,q8,q9,q10):

    inputs = [[q1,q2,q3,q4,q5,q6,q7,q8,q9,q10]]
    result = model.predict(inputs)

    return "Predicted Depression Level: " + result[0]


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

inputs = [gr.Radio([0,1], label=q) for q in questions]

demo = gr.Interface(
    fn=predict,
    inputs=inputs,
    outputs="text",
    title="AI Clinical Decision Support System",
    description="Answer the questions to predict depression risk using a Decision Tree model."
)

demo.launch()