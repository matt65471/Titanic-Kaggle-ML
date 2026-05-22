import pandas as pd
from sklearn import pipeline

test_df = pd.read_csv('./titanic/test.csv')
train_df = pd.read_csv('./titanic/train.csv')

"""
print(test_df.shape)
print(test_df.info())
"""

print("Test info")
print(test_df.info())

print("Train info")
print(train_df.info())

# Age has null, Fare has null, Cabin has null

# Embarked and Fare have no correlation

print(train_df.groupby('Embarked')['Survived'].describe())

# Add parentheses around each condition
# This does the exact same thing

print(train_df['Age'].isnull())

edited = train_df.loc[train_df['Age'].isnull()]

passenger_888 = train_df.loc[train_df['PassengerId'] == 6]

print(edited)

num = train_df.groupby('Embarked')['Fare'].median()
print(num)

num = train_df.groupby('Pclass')['Fare'].median()
print(num)