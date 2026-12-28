import pandas as pd
import matplotlib.pyplot as plt

from sklearn.impute import SimpleImputer
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# Read dataset
df = pd.read_csv("../Task_2/loan_approval_dataset.csv")

# Select numeric columns
X = df[
    [
        "ApplicantIncome",
        "LoanAmount",
        "Credit_History"
    ]
]

# Fill missing values
imputer = SimpleImputer(strategy="median")
X = imputer.fit_transform(X)

wcss = []
silhouette_scores = []

# K-Means for k = 2 to 8
for k in range(2, 9):

    kmeans = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    labels = kmeans.fit_predict(X)

    wcss.append(kmeans.inertia_)

    score = silhouette_score(X, labels)
    silhouette_scores.append(score)

    print(f"k = {k}  Silhouette Score = {score:.3f}")

# Elbow Curve
plt.figure(figsize=(6,4))
plt.plot(range(2,9), wcss, marker="o")
plt.title("Elbow Curve")
plt.xlabel("Number of Clusters")
plt.ylabel("WCSS")
plt.grid(True)
plt.show()

print("\nSilhouette Scores")
for k, score in zip(range(2,9), silhouette_scores):
    print(f"k = {k}: {score:.3f}")