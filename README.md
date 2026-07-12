# 💳 Credit Card Approval Prediction System

A Machine Learning-powered web application that predicts whether a credit card application is likely to be **Approved** or **Rejected** based on an applicant's personal and financial information.

Built using **Python, Flask, Scikit-learn, HTML, CSS, and Random Forest Classifier**.

---

## 📌 Project Overview

Banks receive thousands of credit card applications every day. Reviewing each application manually is time-consuming and may lead to inconsistent decisions.

This project automates the approval process using a Machine Learning model trained on applicant information such as:

- Personal Details
- Employment Information
- Financial Details
- Credit Score
- Existing Loans

The trained **Random Forest Classifier** predicts whether an application is likely to be approved and also provides a confidence score.

---

## 🚀 Features

- Modern responsive Flask web application
- Clean and attractive user interface
- Real-time credit card approval prediction
- Input validation for all applicant details
- Confidence score for predictions
- Automatic model loading
- Automatic model training if no saved model exists
- Applicant summary after prediction

---

## 🖥️ Technology Stack

### Backend
- Python
- Flask

### Machine Learning
- Scikit-learn
- Random Forest Classifier
- Pandas
- NumPy
- Joblib

### Frontend
- HTML5
- CSS3
- Jinja2 Templates

---

## 📂 Project Structure

```
Credit-Card-Approval-Prediction/
│
├── app.py
├── train_model.py
├── requirements.txt
├── credit_model.pkl
│
├── templates/
│   ├── base.html
│   ├── index.html
│   ├── predict.html
│   ├── result.html
│   └── about.html
│
├── static/
│   └── css/
│       └── style.css
│
├── models/
│   └── credit_model.pkl
│
└── README.md
```

---

## 📊 Machine Learning Model

The application uses a **Random Forest Classifier**.

### Data Preprocessing

The pipeline automatically performs:

- One-Hot Encoding for categorical features
- Standard Scaling for numerical features
- Feature transformation
- Prediction

---

## 📋 Input Features

The model predicts approval using **12 applicant features**:

| Feature | Description |
|----------|-------------|
| Gender | Male/Female |
| Age | Applicant Age |
| Education | Education Level |
| Marital Status | Single/Married/Divorced |
| Employment Type | Salaried, Business, etc. |
| Property Area | Urban/Semi-Urban/Rural |
| Annual Income | Annual Income |
| Credit Score | Credit Rating |
| Existing Loans | Number of Current Loans |
| Loan Amount | Requested Loan Amount |
| Loan Term | Loan Duration |
| Dependents | Number of Dependents |

---

## ⚙️ Model Training

The training script (`train_model.py`) performs:

- Synthetic dataset generation
- Data preprocessing
- Feature engineering
- Train/Test split
- Random Forest model training
- Model evaluation
- Saving the trained model using Joblib

The trained model is stored as:

```
models/credit_model.pkl
```

---

## 🌐 Web Application

The Flask application provides three pages:

### 🏠 Home

- Introduction
- Project overview
- Start Prediction button

### 📈 Predict

Users enter:

- Personal information
- Employment information
- Financial information

The application validates the data before prediction.

### ✅ Result

Displays:

- Approval/Rejection status
- Prediction confidence score
- Applicant summary

### ℹ️ About

Provides:

- Project overview
- Features used by the model
- Technology stack

---

## ▶️ Installation

### Clone Repository

```bash
git clone https://github.com/yourusername/Credit-Card-Approval-Prediction.git
```

### Move into Project

```bash
cd Credit-Card-Approval-Prediction
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Run Application

```bash
python app.py
```

The application starts at:

```
http://127.0.0.1:5001
```

---

## 📦 Requirements

```
Flask
scikit-learn
pandas
numpy
joblib
```

Install using:

```bash
pip install -r requirements.txt
```

---

## 🔄 Application Workflow

```
Applicant Details
        │
        ▼
Input Validation
        │
        ▼
Data Preprocessing
        │
        ▼
Random Forest Model
        │
        ▼
Prediction
        │
        ▼
Confidence Score
        │
        ▼
Display Result
```

---

## 🎯 Use Cases

### Scenario 1 – Bank Credit Analyst

A bank employee enters an applicant's financial details and receives an instant approval prediction, reducing manual review time.

---

### Scenario 2 – Risk Assessment

Financial institutions identify high-risk applicants based on credit score, loan amount, income, and existing loans.

---

### Scenario 3 – Customer Eligibility Check

Customers can check whether they are likely to qualify before submitting an official credit card application.

---

## 📈 Future Improvements

- XGBoost Classifier
- Logistic Regression comparison
- Decision Tree comparison
- Explainable AI (SHAP/LIME)
- IBM Watson Cloud Deployment
- User Authentication
- Database Integration
- REST API
- Docker Deployment

---

## 👨‍💻 Author

**Mahesh Todabandi**

Machine Learning | Python | Flask | Data Science

---

## 📜 License

This project is licensed under the MIT License.

---

## ⭐ Support

If you found this project useful:

⭐ Star the repository

🍴 Fork the project

🐛 Report issues

💡 Suggest improvements

---

**Thank you for visiting this repository!**
