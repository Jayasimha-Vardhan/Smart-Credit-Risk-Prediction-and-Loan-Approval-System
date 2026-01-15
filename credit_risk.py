import pandas as pd
df=pd.read_csv('loan.csv',low_memory=False)
print(df.head())
print(df["loan_status"].unique())

# converting loan_status to binary values

df["loan_status"] = df["loan_status"].map({
    "Fully Paid": 0,
    "Current": 0,
    "Charged Off": 1
})
print(df["loan_status"].value_counts())
print(df["loan_status"].value_counts(normalize=True) * 100)
print(df.columns.tolist())
# Selecting relevant columns for analysis (feature selection)
selected_columns = [
    "loan_amnt",
    "term",
    "int_rate",
    "installment",
    "grade",
    "emp_length",
    "home_ownership",
    "annual_inc",
    "verification_status",
    "purpose",
    "dti",
    "delinq_2yrs",
    "open_acc",
    "revol_bal",
    "revol_util",
    "total_acc",
    "pub_rec",
    "loan_status"
]

df = df[selected_columns]

print(df.head())
print("Columns kept:", df.columns.tolist())

# EDA and preprocessing 
print(df.isnull().sum())
df["emp_length"] = df["emp_length"].fillna("Unknown")
df["revol_util"] = df["revol_util"].str.replace("%", "").astype(float)

df["revol_util"] = df["revol_util"].fillna(df["revol_util"].median())
print(df.isnull().sum())

# FEATURE ENGINEERING

df["emp_length"] = df["emp_length"].str.replace(" years", "")
df["emp_length"] = df["emp_length"].str.replace(" year", "")
df["emp_length"] = df["emp_length"].str.replace("< 1", "0")
df["emp_length"] = df["emp_length"].str.replace("10+", "10")
df["emp_length"] = df["emp_length"].replace("Unknown", "0")
df["emp_length"] = df["emp_length"].astype(int)

df["term"] = df["term"].str.replace(" months", "").astype(int)
grade_map = {
    "A": 1,
    "B": 2,
    "C": 3,
    "D": 4,
    "E": 5,
    "F": 6,
    "G": 7
}

df["grade"] = df["grade"].map(grade_map)
df = pd.get_dummies(df, columns=[
    "home_ownership",
    "verification_status",
    "purpose"
], drop_first=True)

df["int_rate"] = df["int_rate"].str.replace("%", "").astype(float)


# MODELING - Train-Test Split

from sklearn.model_selection import train_test_split

X = df.drop("loan_status", axis=1)
y = df["loan_status"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

from sklearn.linear_model import LogisticRegression



lr_model = LogisticRegression(max_iter=1000)

lr_model.fit(X_train, y_train)

from sklearn.metrics import classification_report

y_pred = lr_model.predict(X_test)

print(classification_report(y_test, y_pred))




# Improved balanced model
lr_balanced = LogisticRegression(max_iter=5000, class_weight="balanced")
lr_balanced.fit(X_train_scaled, y_train)

from sklearn.metrics import classification_report

y_pred_bal = lr_balanced.predict(X_test_scaled)

print(classification_report(y_test, y_pred_bal))

# Random Forest Classifier

from sklearn.ensemble import RandomForestClassifier

rf_model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    class_weight="balanced"
)

rf_model.fit(X_train, y_train)

from sklearn.metrics import classification_report

y_pred_rf = rf_model.predict(X_test)

print(classification_report(y_test, y_pred_rf))


# Explainable AI - Feature Importance


feature_names = X_train.columns

coef_df = pd.DataFrame({
    "Feature": feature_names,
    "Coefficient": lr_balanced.coef_[0]
})

coef_df = coef_df.sort_values(by="Coefficient", ascending=False)

print(coef_df.head(10))
print(coef_df.tail(10))

probs = lr_balanced.predict_proba(X_test_scaled)[:, 1]

def loan_decision(prob):
    if prob < 0.30:
        return "APPROVE"
    elif prob < 0.60:
        return "MANUAL REVIEW"
    else:
        return "REJECT"

df_results = X_test.copy()
df_results["Default_Probability"] = probs
df_results["Loan_Decision"] = df_results["Default_Probability"].apply(loan_decision)

print(df_results[["Default_Probability", "Loan_Decision"]].head())

# Final visualization - Confusion Matrix 

from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

cm = confusion_matrix(y_test, y_pred_bal)

plt.figure(figsize=(6,4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix - Balanced Logistic Regression")

plt.show()

# plotting important features

import matplotlib.pyplot as plt
import pandas as pd


feature_importance = pd.DataFrame({
    "Feature": feature_names,
    "Importance": lr_balanced.coef_[0]
})

feature_importance["Abs_Importance"] = feature_importance["Importance"].abs()

#  take top 10 important features
top_features = feature_importance.sort_values(by="Abs_Importance", ascending=False).head(10)

plt.figure(figsize=(8,5))
plt.barh(top_features["Feature"], top_features["Abs_Importance"])
plt.xlabel("Importance Score")
plt.title("Top 10 Important Features for Credit Default Prediction")
plt.gca().invert_yaxis()
plt.show()








