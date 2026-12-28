import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import mean_squared_error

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

# Ridge
ridge_model = Ridge(alpha=1.0)
ridge_model.fit(X_train, y_train)

# Lasso
lasso_model = Lasso(alpha=0.1)
lasso_model.fit(X_train, y_train)

# RMSE
linear_rmse = np.sqrt(
    mean_squared_error(
        y_test,
        linear_model.predict(X_test)
    )
)

ridge_rmse = np.sqrt(
    mean_squared_error(
        y_test,
        ridge_model.predict(X_test)
    )
)

lasso_rmse = np.sqrt(
    mean_squared_error(
        y_test,
        lasso_model.predict(X_test)
    )
)

print("Linear Regression RMSE:", round(linear_rmse, 2))
print("Ridge RMSE:", round(ridge_rmse, 2))
print("Lasso RMSE:", round(lasso_rmse, 2))

print("\nLinear Coefficients")
print(linear_model.coef_)

print("\nRidge Coefficients")
print(ridge_model.coef_)

print("\nLasso Coefficients")
print(lasso_model.coef_)

print(
    "\nLasso Zero Coefficients:",
    np.sum(lasso_model.coef_ == 0)
)