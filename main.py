import pandas as pd
import sklearn

gender_submission_df = pd.read_csv('./titanic/gender_submission.csv')
test_df = pd.read_csv('./titanic/test.csv')
train_df = pd.read_csv('./titanic/train.csv')

"""
print(test_df.shape)
print(test_df.info())
"""

print(test_df.describe())

print(test_df[test_df["Fare"].isnull()])

print(test_df.head)

# Age has null, Fare has null, Cabin has null

