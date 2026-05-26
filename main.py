import pandas as pd
from sklearn import pipeline

test_df = pd.read_csv('./titanic/test.csv')
train_df = pd.read_csv('./titanic/train.csv')

"""
print(test_df.shape)
print(test_df.info())
"""

data = train_df['Age'].isnull()
not_null = train_df[data]
print(not_null["Name"])
