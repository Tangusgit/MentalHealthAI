# Mental Health AI Project

This project analyzes mental health text data using **machine learning**, **deep learning**, and **NLP**.  

---

## Project Overview

- **Scikit-learn:** Logistic Regression on TF-IDF features for emotion classification.  
- **TensorFlow:** LSTM model for sequential text classification.  
- **spaCy:** Named Entity Recognition and simple sentiment analysis.  

---

## Dataset

- Files: `train.txt`, `val.txt`, `test.txt`  
- Format: `text;label`  
- Source: Publicly available mental health text dataset  

---

## Installation  

```bash
git clone <YOUR_REPO_URL>
cd MentalHealthAI

python -m venv venv
# Windows
.\venv\Scripts\activate
# macOS/Linux
source venv/bin/activate

pip install -r requirements.txt


python mental_health_ai.py
  
  Contributors
  Seth Tangus