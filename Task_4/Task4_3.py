import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Read dataset
df = pd.read_csv("../Task_2/loan_approval_dataset.csv")

# Select columns
X = df[
    [
        "ApplicantIncome",
        "CoapplicantIncome",
        "Loan_Amount_Term",
        "Credit_History"
    ]
]

y = df["LoanAmount"]

# Fill missing values
imputer = SimpleImputer(strategy="median")

X = imputer.fit_transform(X)

y = y.fillna(y.median())

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Linear Regression
linear_model = LinearRegression()
linear_model.fit(X_train, y_train)


# RMSE
linear_rmse = np.sqrt(
    mean_squared_error(
        y_test,
        linear_model.predict(X_test)
    )
)


print("Linear Regression RMSE:", round(linear_rmse, 2))


# Predictions
y_pred = linear_model.predict(X_test)


# Model Evaluation

mae = mean_absolute_error(
    y_test,
    y_pred
)

rmse = np.sqrt(
    mean_squared_error(
        y_test,
        y_pred
    )
)

r2 = r2_score(
    y_test,
    y_pred
)


print("\nLinear Regression Results")

print("MAE :", round(mae, 2))
print("RMSE:", round(rmse, 2))
print("R2 Score:", round(r2, 2))


# Mean Baseline

baseline_prediction = np.full(
    len(y_test),
    y_train.mean()
)


baseline_rmse = np.sqrt(
    mean_squared_error(
        y_test,
        baseline_prediction
    )
)


print("\nMean Baseline RMSE:",
      round(baseline_rmse, 2))


# Compare Model with Baseline

if rmse < baseline_rmse:
    print("\nLinear Regression performs better than baseline")
else:
    print("\nBaseline performs better")