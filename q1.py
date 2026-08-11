##################################################

# Wine Classification Using Machine Learning

##################################################

# Step 1: Import Required Libraries

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

##################################################

# Step 2: Get The Data

##################################################

df = pd.read_csv("WinePredictor.csv")

print("Wine Data Set:")
print(df)

print("\nFirst 5 Records:")
print(df.head())

##################################################

# Step 3: Data Analysis

##################################################

print("\nData Set Information:")
print(df.info())

print("\nStatistical Summary:")
print(df.describe())

print("\nMissing Values:")
print(df.isnull().sum())

##################################################

# Step 4: Prepare Data

##################################################

X = df[[
"Alcohol",
"Malicacid",
"Ash",
"Alcalinity of ash",
"Magnesium",
"Total phenols",
"Flavanoids",
"Nonflavanoid phenols",
"Proanthocyanins",
"Color intensity",
"Hue",
"OD280/OD315 of diluted wines",
"Proline"
]]

Y = df["Class"]

##################################################

# Step 5: Split Data

##################################################

X_train, X_test, Y_train, Y_test = train_test_split(
X,
Y,
test_size=0.2,
random_state=42
)

print("\nTraining Data:", X_train.shape)
print("Testing Data:", X_test.shape)

##################################################

# Step 6: Train Model

##################################################

model = DecisionTreeClassifier(random_state=42)

model.fit(X_train, Y_train)

print("\nModel trained successfully.")

##################################################

# Step 7: Test / Prediction

##################################################

Y_pred = model.predict(X_test)

print("\nActual Values:")
print(Y_test.values)

print("\nPredicted Values:")
print(Y_pred)

##################################################

# Step 8: Calculate Accuracy

##################################################

accuracy = accuracy_score(Y_test, Y_pred)

print("\nAccuracy:", accuracy)
print("Accuracy in Percentage:", accuracy * 100, "%")

##################################################

# Step 9: Confusion Matrix

##################################################

cm = confusion_matrix(Y_test, Y_pred)

print("\nConfusion Matrix:")
print(cm)

##################################################

# Step 10: Feature Importance

##################################################

print("\nFeature Importance:")

for feature, importance in zip(X.columns, model.feature_importances_):
    print(feature, ":", importance)
