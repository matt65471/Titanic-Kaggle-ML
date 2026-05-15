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

"""print(train_df.groupby('Pclass')['Fare'].describe())
print(train_df.groupby('Embarked')['Fare'].describe())

sipsp_non_zero = train_df[train_df['SibSp'] != 0]

print(train_df[["Parch", "SibSp","Age"]].corr())"""

print(pd.crosstab(test_df['Pclass'], test_df['Ticket']))

print(test_df['Ticket'])

"""print(pd.crosstab(test_df['Pclass'],test_df['Embarked']))
print(train_df.groupby('Embarked')['Fare'].mean())

print(train_df[["Parch", "Age"]].corr())

print(train_df["Parch"])"""


pclass1_null_cabin = train_df[
    (train_df["Pclass"] == 1) & 
    (train_df["Cabin"].isnull())
]

print(len(pclass1_null_cabin)/((train_df["Pclass"] == 1).sum()))


pclass1_null_cabin = train_df[
    (train_df["Pclass"] == 2) & 
    (train_df["Cabin"].isnull())
]

print(len(pclass1_null_cabin)/((train_df["Pclass"] == 2).sum()))

pclass1_null_cabin = train_df[
    (train_df["Pclass"] == 3) & 
    (train_df["Cabin"].isnull())
]

print(len(pclass1_null_cabin)/((train_df["Pclass"] == 3).sum()))