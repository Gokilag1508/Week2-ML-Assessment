import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression


# Read dataset
df = pd.read_csv("loan_approval_dataset.csv")


# Check dataset
print(df.head())

print(df.shape)

df.info()

print(df.isnull().sum())

# Feature Engineering
# -------------------------------

# Total income
df["TotalIncome"] = (
    df["ApplicantIncome"] +
    df["CoapplicantIncome"]
)

# Income / Loan Amount ratio
df["Income_Loan_Ratio"] = (
    df["TotalIncome"] /
    df["LoanAmount"]
)

# Log transform
df["Log_ApplicantIncome"] = np.log1p(
    df["ApplicantIncome"]
)


# Separate features and target
X = df.drop(
    ["Loan_ID", "Loan_Status"],
    axis=1
)

y = df["Loan_Status"]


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

# KNN Imputer (for comparison)
knn_numeric_transformer = Pipeline(
    steps=[
        ("imputer", KNNImputer(n_neighbors=5)),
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

# Pipeline
pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("model", LogisticRegression(max_iter=1000))
    ]
)

# Cross Validation
cv_scores = cross_val_score(
    pipeline,
    X,
    y,
    cv=5,
    scoring="accuracy"
)

print("Pipeline CV Accuracy:", round(cv_scores.mean(), 2))

# Train pipeline
pipeline.fit(X, y)

# Save pipeline
joblib.dump(
    pipeline,
    "loan_pipeline.pkl"
)

# Load pipeline
loaded_pipeline = joblib.load(
    "loan_pipeline.pkl"
)

# Predict first 3 rows
new_data = X.head(3)

predictions = loaded_pipeline.predict(new_data)

print("Predictions for 3 new rows:", predictions)