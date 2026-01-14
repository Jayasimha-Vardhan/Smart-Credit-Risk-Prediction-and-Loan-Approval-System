# 🏦 Smart Credit Risk Prediction & Loan Approval System

An end-to-end machine learning system that predicts loan default risk and provides business-oriented loan approval recommendations using explainable machine learning.

---

## 📌 Project Overview

Financial institutions face major losses due to loan defaults. This project builds a **credit risk prediction system** that classifies customers into default and non-default categories while prioritizing business impact over raw accuracy.

The system also converts predictions into loan approval decisions:

- ✅ Approve  
- ⚠ Manual Review  
- ❌ Reject  

---

## 🎯 Business Objective

To minimize financial risk by accurately identifying high-risk borrowers while maintaining transparency and interpretability in decision-making.

---

## 📂 Dataset

- **Source:** Lending Club Loan Dataset
- Due to GitHub file size limitations, the full dataset is not stored in this repository.  
Instead, you can download it from the official Kaggle page:

🔗 **Dataset Link:**  
https://www.kaggle.com/datasets/imsparsh/lending-club-loan-dataset-2007-2011 

- **Records:** ~40,000 loans  
- **Target Variable:** `loan_status`  

| Value | Meaning |
|------|--------|
| 0 | Non-default |
| 1 | Default |

---

## 🔵 ML Pipeline

1. Data Loading & Understanding  
2. Feature Selection  
3. Missing Value Handling  
4. Feature Engineering  
5. Train-Test Split  
6. Feature Scaling  
7. Model Training  
8. Imbalance Handling  
9. Model Comparison  
10. Explainable AI  
11. Business Recommendation System  
12. Visualization & Interpretation  

---

## ⚙️ Technologies Used

- Python  
- Pandas, NumPy  
- Scikit-learn  
- Matplotlib

---

---

## ⚖️ Class Imbalance Handling

Since defaulters were only ~14% of the dataset, the data was highly imbalanced. To address this issue, class imbalance was handled using **class-weighted Logistic Regression**, where higher penalty was assigned to the minority (default) class

---

## 🤖 Models Trained

| Model | Purpose |
|------|--------|
| Logistic Regression | Baseline |
| Balanced Logistic Regression | Final Model |
| Random Forest | Comparison |

---

## 🏆 Final Model Selection

Balanced Logistic Regression was selected because:

- It significantly improved recall for defaulters  
- It is interpretable  
- It aligns with banking risk modeling practices  

---

## 📊 Model Performance (Final Model)

| Metric | Value |
|------|------|
| Accuracy | 64% |
| Defaulter Recall | 62% |
| Defaulter Precision | 22% |

Although accuracy decreased, **business value increased significantly** by detecting risky customers.

---

## 🔍 Explainable AI

Using Logistic Regression coefficients, the model identified:

### 🔴 High Risk Drivers
- Interest rate  
- Loan term  
- Credit utilization  
- Small business loan purpose  
- Loan amount  

### 🟢 Low Risk Drivers
- Higher income  
- Lower installment  
- Credit card consolidation purpose  

---

## 🏦 Business Recommendation Logic

| Default Probability | Decision |
|--------------------|---------|
| < 0.30 | APPROVE |
| 0.30 – 0.60 | MANUAL REVIEW |
| > 0.60 | REJECT |

---

## 🧠 Business Impact

The system helps banks:

- Reduce loan losses  
- Improve decision transparency  
- Balance profit and risk  
- Support loan officers with ML recommendations  

---

## ✅ Final Conclusion

The Smart Credit Risk Prediction System successfully combines machine learning with business reasoning to provide reliable, interpretable, and actionable credit risk decisions.

---

## ⚠️ Limitations

- Model trained on historical data only  
- Economic conditions may change  
- Thresholds are business-dependent  

---

## 🚀 Future Improvements

- XGBoost or LightGBM models  
- Real-time deployment  
- API integration  
- Streamlit dashboard  
- Deep learning experimentation  

---



