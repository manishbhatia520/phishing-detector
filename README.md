# Phishing Website Detection Using Machine Learning and Ensemble Learning

## 📌 Project Overview
This project focuses on detecting phishing websites using Machine Learning and Ensemble Learning techniques. It analyzes website and URL-based features to classify websites as legitimate or phishing.

## 🎯 Objectives
- Detect phishing and legitimate websites.
- Apply multiple Machine Learning classification algorithms.
- Compare model performance.
- Explore Ensemble Learning for improved prediction.
- Contribute to website security and cybersecurity awareness.

## 🤖 Machine Learning Algorithms
1. Random Forest Classifier
2. Logistic Regression
3. Decision Tree Classifier

## 🛠️ Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Machine Learning
- Ensemble Learning

## ⚙️ Project Workflow
1. Dataset Collection
2. Data Preprocessing
3. Feature Extraction
4. Exploratory Data Analysis
5. Model Training
6. Model Evaluation
7. Phishing Website Prediction

## 📊 Model Evaluation
Models can be evaluated using:
- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix

## 🔐 Applications
- Phishing Website Detection
- Cybersecurity
- Website Security Analysis
- Online Threat Identification

## 👨‍💻 Author
**Er. Manish**

Computer Engineering | Machine Learning | Data Analytics

---
*This project demonstrates the application of Machine Learning classification techniques to cybersecurity problems.*
- URL-only model is less accurate (~91%) than the full-feature model (~97-98%) because it cannot see page content.
- One dataset only; adversarial evasion and concept drift are not tested.
- Next steps: URL feature extractor for real-time use, stacking ensemble, SHAP explanations, browser extension.

# 🎣 Phishing Website Detection using Machine Learning & Ensemble Techniques

Compares 6 classifiers (SVM, Decision Tree, KNN, AdaBoost, Random Forest, XGBoost) on a Kaggle phishing
dataset of 10,000 websites (5,000 phishing + 5,000 legitimate, 48 features). Features are ranked with
Information Gain, the data is split 80/20, and the best model is served through a Streamlit web app.

Inspired by the seminar report *"Phishing Website Detection Using Machine Learning and Ensemble Techniques"*
(studied article: Zara et al., IEEE Access, 2024), which uses a different dataset (11,055 websites).
Results below are from **this** project's dataset and are not the paper's numbers.

## Project structure
```
app.py                              Streamlit app (URL checker + feature-based checker)
core.py                             URL feature extraction + model training used by the app
train.py                            feature selection + training + evaluation of 6 models
data/Phishing_Legitimate_full.csv   dataset (add the Kaggle page link/credit here)
models/                             files saved by train.py
reports/                            results.csv, confusion_matrix.png, top_features.png
```

## How to run
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python train.py            # top-10 features by information gain (use --top 0 for all 48)
streamlit run app.py
```

## Results (80/20 split, random_state = 42, phishing = positive class)
**Top-10 features by information gain** (default run, saved model):

| Model         |   Accuracy |   Precision |   Recall |    F1 |   5-fold CV Acc |
|:--------------|-----------:|------------:|---------:|------:|----------------:|
| Random Forest |      97.35 |       97.11 |     97.6 | 97.36 |           96.13 |
| XGBoost       |      97.15 |       97.1  |     97.2 | 97.15 |           96.32 |
| AdaBoost      |      95.95 |       95.36 |     96.6 | 95.98 |           94.85 |
| Decision Tree |      95.5  |       95.23 |     95.8 | 95.51 |           94.74 |
| KNN           |      94.6  |       94.07 |     95.2 | 94.63 |           93.02 |
| SVM           |      94.35 |       94.57 |     94.1 | 94.34 |           93.24 |

**All 48 features** (`python train.py --top 0`):

| Model | Accuracy | Precision | Recall | F1 | 5-fold CV Acc |
|---|---|---|---|---|---|
| XGBoost | 98.65 | 98.50 | 98.80 | 98.65 | 97.98 |
| Random Forest | 98.50 | 98.79 | 98.20 | 98.50 | 97.51 |
| AdaBoost | 97.25 | 96.64 | 97.90 | 97.27 | 95.84 |
| SVM | 96.90 | 96.16 | 97.70 | 96.92 | 95.17 |
| Decision Tree | 96.40 | 96.12 | 96.70 | 96.41 | 95.14 |
| KNN | 96.15 | 95.56 | 96.80 | 96.17 | 93.44 |

Observations: ensemble models (XGBoost, Random Forest) lead in both runs; using all features gives about
1 percentage point more accuracy than the top 10. Recall is the share of phishing sites caught.
Results come from a single split plus 5-fold CV on one dataset, so treat them as indicative.

## URL checker (type a URL, get a verdict)
The dataset has no raw URLs, only pre-computed features. So the URL tab uses the 20 dataset features that can be
computed from the **URL text alone** (length, dots, dashes, digits, IP address, sensitive words, ...) and trains
a Random Forest on only those columns. Held-out accuracy of this URL-only model: **about 90.8%**
(precision 90.0%, recall 91.8%). It never opens the website, and the feature definitions are my best match to the
dataset's columns, so use it as a learning demo, not as real protection. The URL is normalised to `http://` because
almost all URLs in the dataset use http.

