import pandas as pd

train_df = pd.read_csv('./titanic/train.csv')

print("True survival rate by Pclass:")
print(train_df.groupby("Pclass")["Survived"].mean().to_string())
