#!/usr/bin/env python
# coding: utf-8

# 
# 
# Final Project: Diabetes Prediction Using Logistic Regression:


import pandas as pd #
import numpy as np
import matplotlib 
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, classification_report

import warnings
warnings.filterwarnings('ignore')

df = pd.read_csv("diabetes_prediction_dataset 3.csv") # loading data 
data = df


print("Shape of the dataset:", df.shape)

df.head()

df['gender'].unique() #Finding out unique values in gender before coding it

df = df[df['gender'] != 'Other']
gender_mapping = {'Male': 1, 'Female': 0}
df['gender'] = df['gender'].map(gender_mapping).astype(int)

df.head()

print("Information about the dataset:")
df.info()
print("Missing values in the dataset:")  
print(df.isnull().sum())
print(df.columns)
print(df.isnull().sum())

df['diabetes'].value_counts()

f, ax = plt.subplots(figsize=(8, 6))
ax = sns.countplot(x="diabetes", data=df)
plt.show()

numeric_columns = ['gender', 'age', 'bmi', 'HbA1c_level', "diabetes"]  # Replace with actual numeric columns
print(df[numeric_columns])
mean_values = df[numeric_columns].mean()

sum_values = df[numeric_columns].sum()

range_values = df[numeric_columns].max() - df[numeric_columns].min()

print("Mean of numeric columns:")
print(mean_values)

print("Sum of numeric columns:")
print(sum_values)

print("Range of numeric columns:")
print(range_values)

numeric_columns = ['gender', 'age', 'bmi', 'HbA1c_level'] 
for column in numeric_columns:
    plt.figure(figsize=(10, 6))
    plt.hist(df[column], bins=20, edgecolor='k')
    plt.xlabel(column)
    plt.ylabel('Frequency')
    plt.title(f'Distribution of {column}')
    plt.show()

df['gender'].value_counts()

plt.figure(figsize=(10, 6))
plt.scatter(data['bmi'], data['blood_glucose_level'], c=data['diabetes'], cmap='viridis', alpha=0.5)
plt.xlabel('BMI')
plt.ylabel('Blood Glucose Level')
plt.title('BMI vs. Blood Glucose Level (colored by Diabetes Status)')
plt.colorbar(label='Diabetes Status')
plt.show()

plt.figure(figsize=(10, 6))
plt.scatter(data['gender'], data['blood_glucose_level'], c=data['diabetes'], cmap='viridis', alpha=0.5)
plt.xlabel('gender')
plt.ylabel('Blood Glucose Level')
plt.title('gender vs. Blood Glucose Level (colored by Diabetes Status)')
plt.colorbar(label='Diabetes Status')
plt.show()

import matplotlib.pyplot as plt
import seaborn as sns

# Plot BMI vs. Diabetes
plt.figure(figsize=(10, 6))
sns.boxplot(x='diabetes', y='bmi', data=data)
plt.title('BMI vs Diabetes')
plt.show()

# Plot Hypertension vs. Diabetes
plt.figure(figsize=(10, 6))
sns.countplot(x='diabetes', hue='hypertension', data=data)
plt.title('Hypertension vs Diabetes')
plt.show()

# Plot HbA1c Level vs. Diabetes
plt.figure(figsize=(10, 6))
sns.boxplot(x='diabetes', y='HbA1c_level', data=data)
plt.title('HbA1c Level vs Diabetes')
plt.show()

# Plot Blood Glucose vs. Diabetes
plt.figure(figsize=(10, 6))
sns.boxplot(x='diabetes', y='blood_glucose_level', data=data)
plt.title('Blood Glucose vs Diabetes')
plt.show()

# Plot Heart Disease vs. Diabetes
plt.figure(figsize=(10, 6))
sns.countplot(x='diabetes', hue='heart_disease', data=data)
plt.title('Heart Disease vs Diabetes')
plt.show()

import pandas as pd
import numpy as np
df = pd.DataFrame(df)

import pandas as pd
print(pd.__version__)

correlation_matrix = df.corr()

plt.figure(figsize=(10,8))
plt.title('Correlation Heatmap')
a = sns.heatmap(correlation_matrix, square=True, annot=True, fmt='.2f', linecolor='white')
a.set_xticklabels(a.get_xticklabels(), rotation=90)
a.set_yticklabels(a.get_yticklabels(), rotation=30)           
plt.show()

correlation_matrix = df.corr(numeric_only=True)
print(correlation_matrix)
plt.figure(figsize=(0, 10))
corr_matrix = data.corr(numeric_only=True)
sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', linewidths=0.5)
plt.title('Correlation Heatmap')
plt.show()

f, ax = plt.subplots(figsize=(8, 6))
ax = sns.countplot(x="gender", hue="diabetes", data=df)
plt.show()
ax = sns.catplot(x="diabetes", col="gender", data=df, kind="count", height=5, aspect=1)

f, ax = plt.subplots(figsize=(8, 6))
ax = sns.countplot(y="gender", hue="diabetes", data=df)
plt.show()

correlation = df.corr()

correlation['diabetes'].sort_values(ascending=False)

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
print(df.columns)

# Separate features (X) and target variable (y)
# Separate features (X) and target variable (y)
features_to_include = ['bmi', 'HbA1c_level', 'blood_glucose_level', 'hypertension', 'heart_disease']
X = data[features_to_include]  # Features
y = data['diabetes']  # Target variable



import pandas as pd 
from sklearn.model_selection import train_test_split

features_to_include = ['gender', 'age','bmi', 'HbA1c_level', 'blood_glucose_level', 'hypertension', 'heart_disease']
X = df[features_to_include]  # Features
y = df['diabetes']  # Target variable


X_train, X_test, y_train, y_test = train_test_split(X,y,train_size=0.7)
from sklearn.linear_model import LogisticRegression
model = LogisticRegression()

model.fit(X_train, y_train)

model.score(X_test, y_test)

y_predict=model.predict([[0, 77, 31.7, 6.5, 280, 0, 0]])
print(y_predict)


import seaborn as sns
# x = data['bmi'] 
# y = data['diabetes'] 
# sns.regplot(x=x, y=y, data=data, logistic=True, ci=None)

# In[365]:
# x = data['bmi'] 
# y = data['HbA1c_level'] 
# sns.regplot(x=x, y=y, data=data, logistic=False, ci=None)  # Use logistic=False for continuous HbA1c_level

y_pred = model.predict(X_test)

acc = accuracy_score(y_test, y_pred)
print(f"Accuracy: {acc * 100:.2f}%")
print(classification_report(y_test, y_pred))

