---
title: Depression Detection CDSS
emoji: 🧠
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 6.8.0
app_file: app.py
pinned: false
---
# AI-Based Clinical Decision Support System (CDSS) for Depression Detection
This project is an AI-based CDSS prototype that predicts depression level (`None`, `Mild`, `High`) from responses to 10 mental health screening questions.
## Project Objective
To build and deploy a simple decision-support tool that demonstrates how machine learning can assist in early depression risk assessment.
## Model Used
- Algorithm: `DecisionTreeClassifier` (scikit-learn)
- Training setup: model trained on a generated dataset based on 10 binary symptom indicators
- Output classes: `None`, `Mild`, `High`
## Features
- Interactive Gradio web interface
- 10-question symptom-based screening input
- Instant prediction of depression level
- Public deployment for easy access and demonstration
## Tech Stack
- Python
- Gradio
- scikit-learn
- pandas
- numpy
## Live Demo
- Hugging Face Space: https://modi-modi-modi19999modi-hehe2.hf.space/
## Repository
- GitHub: https://github.com/OmBhombe/depression-detection
## Run Locally
1. Clone the repository
2. Install dependencies:
   `pip install -r requirements.txt`
3. Run the app:
   `python app.py`
4. Open the local Gradio URL shown in the terminal
## Notes
- This project is for educational/academic use and demonstration purposes.
- It is not a replacement for professional clinical diagnosis.
