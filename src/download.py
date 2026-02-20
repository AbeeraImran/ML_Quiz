import pandas as pd
import os

print("Downloading Titanic dataset...")
url = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
df = pd.read_csv(url)

os.makedirs('data', exist_ok=True)
df.to_csv('data/raw_data.csv', index=False)
print("Dataset downloaded and saved to data/raw_data.csv")