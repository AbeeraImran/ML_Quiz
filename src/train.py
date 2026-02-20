import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import pickle
import os

print("Loading processed Titanic data...")
X_train = pd.read_csv('data/processed/X_train.csv')
X_test = pd.read_csv('data/processed/X_test.csv')
y_train = pd.read_csv('data/processed/y_train.csv').values.ravel()
y_test = pd.read_csv('data/processed/y_test.csv').values.ravel()

print("Training Logistic Regression model...")
model = LogisticRegression()
model.fit(X_train, y_train)

print("Evaluating model...")
predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)
print(f"Accuracy: {accuracy * 100:.2f}%")

print("Saving model to /models/...")
os.makedirs('models', exist_ok=True)
with open('models/logistic_model.pkl', 'wb') as f:
    pickle.dump(model, f)
print("Model training and saving complete!")
# update