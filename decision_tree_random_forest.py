import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import cross_val_score

# Create folders
os.makedirs("images", exist_ok=True)
os.makedirs("output", exist_ok=True)

# Load dataset
df = pd.read_csv("dataset/heart.csv")

print("First 5 Rows:")
print(df.head())

print("\nDataset Information:")
df.info()

print("\nMissing Values:")
print(df.isnull().sum())

print("\nSummary Statistics:")
print(df.describe())

# Features and Target
X = df.drop("target", axis=1)
y = df["target"]

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Decision Tree
dt_model = DecisionTreeClassifier(random_state=42)
dt_model.fit(X_train, y_train)

dt_pred = dt_model.predict(X_test)

print("\nDecision Tree Accuracy :",
      accuracy_score(y_test, dt_pred))

# Decision Tree Visualization
plt.figure(figsize=(20,10))

plot_tree(
    dt_model,
    filled=True,
    feature_names=X.columns,
    class_names=["No Disease", "Disease"]
)

plt.savefig(
    "images/decision_tree.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# Prevent Overfitting
dt_limited = DecisionTreeClassifier(
    max_depth=3,
    random_state=42
)

dt_limited.fit(X_train, y_train)

limited_pred = dt_limited.predict(X_test)

print("\nLimited Tree Accuracy :",
      accuracy_score(y_test, limited_pred))

# Random Forest
rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

rf_model.fit(X_train, y_train)

rf_pred = rf_model.predict(X_test)

print("\nRandom Forest Accuracy :",
      accuracy_score(y_test, rf_pred))

# Compare Models
print("\nModel Comparison")
print("Decision Tree Accuracy :",
      accuracy_score(y_test, dt_pred))

print("Random Forest Accuracy :",
      accuracy_score(y_test, rf_pred))

# Feature Importance
importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": rf_model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nFeature Importance")
print(importance)

# Plot Feature Importance
plt.figure(figsize=(10,6))

sns.barplot(
    data=importance,
    x="Importance",
    y="Feature"
)

plt.title("Feature Importance")

plt.savefig(
    "images/feature_importance.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# Cross Validation
scores = cross_val_score(
    rf_model,
    X,
    y,
    cv=5
)

print("\nCross Validation Scores:")
print(scores)

print("\nAverage Accuracy:",
      scores.mean())

# Save Feature Importance
importance.to_csv(
    "output/feature_importance.csv",
    index=False
)

print("\nFeature Importance saved successfully!")

print("\nTask 5 Completed Successfully!")