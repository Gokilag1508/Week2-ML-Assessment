import pandas as pd

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler

import matplotlib.pyplot as plt


# Read dataset
df = pd.read_excel("Telco_customer_churn.xlsx")


# Understand dataset
print(df.head())

print(df.shape)

df.info()

print(df.isnull().sum())


# Remove columns which cause data leakage
df = df.drop(
    ["Churn Label", "Churn Score", "Churn Reason"],
    axis=1
)


# Convert Total Charges into numeric
df["Total Charges"] = pd.to_numeric(
    df["Total Charges"],
    errors="coerce"
)

# Fill missing values in Total Charges
df["Total Charges"] = df["Total Charges"].fillna(
    df["Total Charges"].median()
)


# Convert categorical columns into numbers
for column in df.select_dtypes(include="object").columns:
    encoder = LabelEncoder()
    df[column] = encoder.fit_transform(df[column].astype(str))


# Separate features and target
X = df.drop("Churn Value", axis=1)
y = df["Churn Value"]


# Split data into train, validation and test
X_train_temp, X_test, y_train_temp, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


X_train, X_val, y_train, y_val = train_test_split(
    X_train_temp,
    y_train_temp,
    test_size=0.25,
    random_state=42,
    stratify=y_train_temp
)


print("Training data:", X_train.shape)
print("Validation data:", X_val.shape)
print("Test data:", X_test.shape)



# Decision Tree overfitting check

depth_values = [1, 3, 5, 10, None]

train_accuracy = []
val_accuracy = []


for depth in depth_values:

    model = DecisionTreeClassifier(
        max_depth=depth,
        random_state=42
    )

    model.fit(X_train, y_train)

    train_prediction = model.predict(X_train)
    val_prediction = model.predict(X_val)


    train_score = accuracy_score(
        y_train,
        train_prediction
    )

    val_score = accuracy_score(
        y_val,
        val_prediction
    )


    train_accuracy.append(train_score)
    val_accuracy.append(val_score)


    print(
        "Depth:", depth,
        "Train Accuracy:", round(train_score, 2),
        "Validation Accuracy:", round(val_score, 2)
    )


# Plot train vs validation accuracy

plt.figure(figsize=(8,5))

plt.plot(
    depth_values,
    train_accuracy,
    marker="o",
    label="Train Accuracy"
)

plt.plot(
    depth_values,
    val_accuracy,
    marker="o",
    label="Validation Accuracy"
)


plt.xlabel("Max Depth")
plt.ylabel("Accuracy")
plt.title("Decision Tree Overfitting")

plt.legend()

plt.show()



# Logistic Regression 5 fold cross validation

logistic_model = LogisticRegression(
    max_iter=1000
)


cv_scores = cross_val_score(
    logistic_model,
    X_train,
    y_train,
    cv=5
)


print("CV Scores:", cv_scores)

print(
    "CV Mean:",
    round(cv_scores.mean(), 2)
)

print(
    "CV Standard Deviation:",
    round(cv_scores.std(), 2)
)



# Data leakage example - wrong way
scaler = StandardScaler()

X_scaled_wrong = scaler.fit_transform(X)

print("Wrong scaling completed")
print(X_scaled_wrong.shape)



# Correct way - fit scaler only on training data

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)

X_val_scaled = scaler.transform(X_val)

X_test_scaled = scaler.transform(X_test)


print("Correct scaling completed")
print("Train:", X_train_scaled.shape)
print("Validation:", X_val_scaled.shape)
print("Test:", X_test_scaled.shape)