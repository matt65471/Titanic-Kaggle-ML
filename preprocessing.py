from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer # Allows you to apply different preprocesses to different columns
from sklearn.impute import SimpleImputer # fills in missing null values
from sklearn.preprocessing import StandardScaler, OneHotEncoder # Standard scaler standardizes numberic columns, OneHotEncoder for categorial
from sklearn.base import BaseEstimator, TransformerMixin
import numpy as np
import pandas as pd
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.model_selection import train_test_split

# Model imports
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, HistGradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC


train_df = pd.read_csv('./titanic/train.csv')
test_df = pd.read_csv('./titanic/test.csv')

# Most likely we can get rid of name, passengerId, and cabin. Cabin is heavily correlated to Pclass and there are no Pclass null values.
# There are null values for Age, Fare, Cabin, and Embarked

# The key idea for Fare is that Pclass is heavily correlated to Fare. We still need to use standard scaler on this.
class FareFeatureEngineer(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        self.fare_medians_ = X.groupby("Pclass")["Fare"].median()
        return self
    
    def transform(self, X):
        X = X.copy()

        X["Fare"] = X["Fare"].fillna(
            X["Pclass"].map(self.fare_medians_)
        )

        return X
    
# Cabin will be 1 if one exists. If it is null, we will make it 1 if it is pclass = 1 else we make it 0
class CabinFeatureEngineer(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()

        X["CabinKnown"] = X["Cabin"].notnull().astype(int)

        return X

class TitleFeatureEngineer(BaseEstimator, TransformerMixin):
    def __init__(self):
        self.common_titles = ["Mr", "Miss", "Mrs", "Master"]

    def fit(self, X, y=None):
        self.is_fitted_ = True
        return self

    def transform(self, X):
        X = X.copy()

        X["Title"] = X["Name"].str.extract(r",\s*([^\.]+)\.", expand=False)

        X["Title"] = X["Title"].replace({
            "Mlle": "Miss",
            "Ms": "Miss",
            "Mme": "Mrs"
        })

        X["Title"] = X["Title"].apply(
            lambda title: title if title in self.common_titles else "Rare"
        )

        return X

class AgeGroupImputer(BaseEstimator, TransformerMixin):
    """Fill missing Age using median Age per Sex, Pclass, and Title."""

    def fit(self, X, y=None):
        self.age_medians_ = (
            X.groupby(["Sex", "Pclass", "Title"], observed=True)["Age"].median()
        )
        self.global_median_ = X["Age"].median()
        self.is_fitted_ = True
        return self

    def transform(self, X):
        X = X.copy()
        medians = self.age_medians_.reset_index(name="_age_median")
        X = X.merge(medians, on=["Sex", "Pclass", "Title"], how="left")
        X["Age"] = X["Age"].fillna(X["_age_median"]).fillna(self.global_median_)
        return X.drop(columns=["_age_median"])


class AgeGroupBinner(BaseEstimator, TransformerMixin):
    """Bin Age into Child, Teen, Young adult, Adult, and Senior."""

    AGE_BINS = [-0.001, 12, 18, 33, 60, np.inf]
    AGE_LABELS = ["Child", "Teen", "Young adult", "Adult", "Senior"]

    def fit(self, X, y=None):
        self.is_fitted_ = True
        return self

    def transform(self, X):
        X = X.copy()
        X["AgeGroup"] = pd.cut(
            X["Age"],
            bins=self.AGE_BINS,
            labels=self.AGE_LABELS,
            right=True,
            include_lowest=True,
        )
        return X


age_pipeline = Pipeline([
    ("impute", AgeGroupImputer()),
    ("bin", AgeGroupBinner()),
])

class FamilyFeatureEngineer(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        self.is_fitted_ = True
        return self

    def transform(self, X):
        X = X.copy()

        # Total people traveling together, including the passenger
        X["FamilySize"] = X["SibSp"] + X["Parch"] + 1

        # 1 if passenger is alone, 0 otherwise
        X["IsAlone"] = (X["FamilySize"] == 1).astype(int)

        return X

features = Pipeline([
    ("fare_feature", FareFeatureEngineer()),
    ("cabin_feature", CabinFeatureEngineer()),
    ("family_feature", FamilyFeatureEngineer())
])

# Use for age and fare to standarize
numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# Use this for embarked and pclass
cat_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessing = ColumnTransformer([
    ("num", numeric_pipeline, ["Fare", "SibSp", "Parch", "FamilySize", "IsAlone"]),
    ("cat", cat_pipeline, ["Embarked", "Pclass", "Sex", "Cabin", "Title", "AgeGroup"]),
])

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(random_state=42),
    "KNN": KNeighborsClassifier(),
    "SVM": SVC()
}

X_cv = train_df.drop(columns=["PassengerId", "Survived", "Ticket"])
y_cv = train_df["Survived"]

X_test = test_df.drop(columns=["PassengerId", "Ticket"])

best_model = None
best_prediction = -float('inf')
best_model_prob = []

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

for name, model in models.items():
    full_pipeline = Pipeline([
        ("features", features),
        ("title_feature", TitleFeatureEngineer()),
        ("age_feature", age_pipeline),
        ("preprocessing", preprocessing),
        ("model", model),
    ])

    scores = cross_val_score(
        full_pipeline,
        X_cv,
        y_cv,
        cv=cv,
        scoring="accuracy"
    )

    mean = scores.mean()

    if mean > best_prediction:
        best_prediction = mean
        best_model = model
        best_model_prob = scores
    elif mean == best_prediction:
        print("TIE")

print(f"Best model is {best_model} with prediction accuracy of {best_prediction} and specific probabilities of {best_model_prob}")

X_all = train_df.drop(columns=["Survived"])
y_all = train_df["Survived"]

X_tr, X_val, y_tr, y_val = train_test_split(
    X_all,
    y_all,
    test_size=0.2,
    stratify=y_all,
    random_state=42,
)

full_pipeline = Pipeline([
    ("features", features),
    ("title_feature", TitleFeatureEngineer()),
    ("age_feature", age_pipeline),
    ("preprocessing", preprocessing),
    ("model", best_model),
])

full_pipeline.fit(X_tr, y_tr)
y_val_pred = full_pipeline.predict(X_val)

errors = X_val.copy()
errors["actual"] = y_val
errors["predicted"] = y_val_pred
errors["wrong"] = errors["actual"] != errors["predicted"]

wrong_rows = errors[errors["wrong"]]
print(wrong_rows.head())

false_positives = errors[
    (errors["actual"] == 0) & (errors["predicted"] == 1)
]

false_negatives = errors[
    (errors["actual"] == 1) & (errors["predicted"] == 0)
]

print(false_positives.head(10))
print(false_negatives.head(10))

# Key errors currently are false negatives for males in first calsses (predicting they die when they survive)
# and for females in general for third class since is unsure.
# This means that it does good with generalization but does bad with exceptions. May need to add more classifications for 
# gender and family.

