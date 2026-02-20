import pandas as pd
from sklearn.model_selection import train_test_split
import os

print("Loading raw Titanic data...")
df = pd.read_csv('data/raw_data.csv')

print("Selecting features and handling missing values...")
# Fill missing ages with the mean
df['Age'] = df['Age'].fillna(df['Age'].mean())
# Encode 'Sex' to numbers so Logistic Regression can read it
df['Sex'] = df['Sex'].map({'male': 0, 'female': 1})

# Select our basic features and the target (Survived)
X = df[['Pclass', 'Sex', 'Age', 'Fare']]
y = df['Survived']

print("Splitting data into train/test...")
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("Saving processed data to /data/processed/...")
os.makedirs('data/processed', exist_ok=True)
X_train.to_csv('data/processed/X_train.csv', index=False)
X_test.to_csv('data/processed/X_test.csv', index=False)
y_train.to_csv('data/processed/y_train.csv', index=False)
y_test.to_csv('data/processed/y_test.csv', index=False)
print("Preprocessing complete!")