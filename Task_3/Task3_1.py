import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from sklearn.metrics import accuracy_score


# Read dataset
df = pd.read_csv("../Task_2/loan_approval_dataset.csv")


# Feature Engineering
df["TotalIncome"] = (
    df["ApplicantIncome"] +
    df["CoapplicantIncome"]
)

df["Income_Loan_Ratio"] = (
    df["TotalIncome"] /
    df["LoanAmount"]
)

df["Log_ApplicantIncome"] = np.log1p(
    df["ApplicantIncome"]
)


# Features and Target
X = df.drop(
    ["Loan_ID", "Loan_Status"],
    axis=1
)

y = df["Loan_Status"].map(
    {"Y": 1, "N": 0}
)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# Numerical columns
numeric_features = [
    "ApplicantIncome",
    "CoapplicantIncome",
    "LoanAmount",
    "Loan_Amount_Term",
    "Credit_History",
    "TotalIncome",
    "Income_Loan_Ratio",
    "Log_ApplicantIncome"
]

# Ordinal column
ordinal_features = [
    "Education"
]

# Categorical columns
categorical_features = [
    "Gender",
    "Married",
    "Dependents",
    "Self_Employed",
    "Property_Area"
]


# Numeric preprocessing
numeric_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]
)

# Ordinal preprocessing
ordinal_transformer = Pipeline(
    steps=[
        (
            "encoder",
            OrdinalEncoder(
                categories=[["Not Graduate", "Graduate"]]
            )
        )
    ]
)

# Categorical preprocessing
categorical_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]
)

# Column Transformer
preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("ord", ordinal_transformer, ordinal_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)


# Logistic Regression
logistic_pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("model", LogisticRegression(max_iter=1000))
    ]
)

# Decision Tree
decision_tree_pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("model", DecisionTreeClassifier(random_state=42))
    ]
)

# Random Forest
random_forest_pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "model",
            RandomForestClassifier(
                n_estimators=100,
                random_state=42,
                oob_score=True
            )
        )
    ]
)

# XGBoost
xgb_pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "model",
            XGBClassifier(
                random_state=42,
                eval_metric="logloss"
            )
        )
    ]
)



# Train Logistic Regression
logistic_pipeline.fit(X_train, y_train)
logistic_pred = logistic_pipeline.predict(X_test)

print("Logistic Regression Accuracy:",
      round(accuracy_score(y_test, logistic_pred), 2))


# Predict probability
probabilities = logistic_pipeline.predict_proba(X_test[:5])

print("\nPredict Probabilities (First 5 Rows):")
print(probabilities)

print("\nPredicted Classes:")
print(logistic_pipeline.predict(X_test[:5]))


# Train Decision Tree
decision_tree_pipeline.fit(X_train, y_train)
dt_pred = decision_tree_pipeline.predict(X_test)

print("\nDecision Tree Accuracy:",
      round(accuracy_score(y_test, dt_pred), 2))


# Train Random Forest
random_forest_pipeline.fit(X_train, y_train)
rf_pred = random_forest_pipeline.predict(X_test)

print("\nRandom Forest Accuracy:",
      round(accuracy_score(y_test, rf_pred), 2))

print("Random Forest OOB Score:",
      round(random_forest_pipeline.named_steps["model"].oob_score_, 2))


# Train XGBoost
xgb_pipeline.fit(X_train, y_train)
xgb_pred = xgb_pipeline.predict(X_test)

print("\nXGBoost Accuracy:",
      round(accuracy_score(y_test, xgb_pred), 2))


# Feature names after preprocessing
feature_names = (
    numeric_features
    + ordinal_features
    + list(
        random_forest_pipeline.named_steps["preprocessor"]
        .named_transformers_["cat"]
        .named_steps["encoder"]
        .get_feature_names_out(categorical_features)
    )
)


# Random Forest Feature Importance
rf_importance = pd.Series(
    random_forest_pipeline.named_steps["model"].feature_importances_,
    index=feature_names
).sort_values(ascending=False)

print("\nTop 5 Random Forest Features")
print(rf_importance.head())


# XGBoost Feature Importance
xgb_importance = pd.Series(
    xgb_pipeline.named_steps["model"].feature_importances_,
    index=feature_names
).sort_values(ascending=False)

print("\nTop 5 XGBoost Features")
print(xgb_importance.head())