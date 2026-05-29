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
    
class DeckFeatureEngineer(BaseEstimator, TransformerMixin):
    """Known deck letter when Cabin exists; Sex_Pclass profile when it does not."""

    NO_CABIN_DECK = "_NoCabin_"
    WITH_CABIN_PROFILE = "WithCabin"

    def fit(self, X, y=None):
        self.is_fitted_ = True
        return self

    def transform(self, X):
        X = X.copy()
        has_cabin = X["Cabin"].notna()
        X["HasCabin"] = has_cabin.astype(int)

        X["Deck"] = X["Cabin"].str[0]
        X.loc[~has_cabin, "Deck"] = self.NO_CABIN_DECK

        profile = (
            X["Sex"].astype(str) + "_P" + X["Pclass"].astype(int).astype(str)
        )
        X["NoCabinProfile"] = np.where(
            has_cabin, self.WITH_CABIN_PROFILE, profile
        )
        return X


class TitleFeatureEngineer(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        self.is_fitted_ = True
        return self

    def transform(self, X):
        X = X.copy()

        X["Title"] = X["Name"].str.extract(r",\s*([^\.]+)\.", expand=False)

        X["Title"] = X["Title"].replace({
            "Mlle": "Miss",
            "Ms": "Miss",
            "Mme": "Mrs",
        })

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
        X["FarePerPerson"] = X["Fare"] / X["FamilySize"]

        return X

features = Pipeline([
    ("fare_feature", FareFeatureEngineer()),
    ("deck_feature", DeckFeatureEngineer()),
    ("family_feature", FamilyFeatureEngineer()),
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
    ("num", numeric_pipeline, ["Fare", "FarePerPerson", "FamilySize", "HasCabin"]),
    ("cat", cat_pipeline, [
        "Embarked", "Pclass", "Deck", "NoCabinProfile", "Title", "AgeGroup",
    ]),
])

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(
    max_depth=3,
    min_samples_leaf=10,
    random_state=42
),
    "Random Forest": RandomForestClassifier(
    n_estimators=300,
    max_depth=4,
    min_samples_leaf=5,
    min_samples_split=10,
    random_state=42
),
    "Gradient Boosting": GradientBoostingClassifier(
    n_estimators=100,
    learning_rate=0.03,
    max_depth=2,
    min_samples_leaf=5,
    random_state=42
),
    "KNN": KNeighborsClassifier(),
    "SVM": SVC()
}

def make_full_pipeline(model):
    return Pipeline([
        ("features", features),
        ("title_feature", TitleFeatureEngineer()),
        ("age_feature", age_pipeline),
        ("preprocessing", preprocessing),
        ("model", model),
    ])


DEFAULT_MODEL = GradientBoostingClassifier(
    n_estimators=100,
    learning_rate=0.03,
    max_depth=2,
    min_samples_leaf=5,
    random_state=42,
)


X_cv = train_df.drop(columns=["PassengerId", "Survived", "Ticket"])
y_cv = train_df["Survived"]

X_test = test_df.drop(columns=["PassengerId", "Ticket"])

best_model = None
best_prediction = -float("inf")
best_model_prob = []


def select_best_model():
    global best_model, best_prediction, best_model_prob

    best_model = None
    best_prediction = -float("inf")
    best_model_prob = []

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    for name, model in models.items():
        scores = cross_val_score(
            make_full_pipeline(model),
            X_cv,
            y_cv,
            cv=cv,
            scoring="accuracy",
        )
        mean = scores.mean()
        if mean > best_prediction:
            best_prediction = mean
            best_model = model
            best_model_prob = scores
        elif mean == best_prediction:
            print("TIE")

    print(
        f"Best model is {best_model} with prediction accuracy of "
        f"{best_prediction} and specific probabilities of {best_model_prob}"
    )
    return best_model


def run_validation_analysis():
    X_all = train_df.drop(columns=["Survived"])
    y_all = train_df["Survived"]

    X_tr, X_val, y_tr, y_val = train_test_split(
        X_all,
        y_all,
        test_size=0.2,
        stratify=y_all,
        random_state=42,
    )

    full_pipeline = make_full_pipeline(best_model)
    full_pipeline.fit(X_tr, y_tr)
    y_val_pred = full_pipeline.predict(X_val)

    errors = X_val.copy()
    errors["actual"] = y_val
    errors["predicted"] = y_val_pred
    errors["wrong"] = errors["actual"] != errors["predicted"]

    print(errors[errors["wrong"]].head())

    false_positives = errors[
        (errors["actual"] == 0) & (errors["predicted"] == 1)
    ]
    false_negatives = errors[
        (errors["actual"] == 1) & (errors["predicted"] == 0)
    ]

    print("False positives")
    print(false_positives.head(10))
    print("False negatives")
    print(false_negatives.head(10))

    no_cabin = errors["Cabin"].isna()
    fp_no_cabin = false_positives[false_positives["Cabin"].isna()]
    print(
        f"\nMissing-cabin false positives: {len(fp_no_cabin)} / {no_cabin.sum()} "
        f"no-cabin rows in validation"
    )
    if len(fp_no_cabin) > 0:
        print(fp_no_cabin.groupby(["Pclass", "Sex"]).size())


def write_submission(model=None, output_path="./titanic/submission.csv"):
    model = model if model is not None else best_model
    pipeline = make_full_pipeline(model)
    X_train_full = train_df.drop(columns=["PassengerId", "Survived", "Ticket"])
    y_train_full = train_df["Survived"]
    pipeline.fit(X_train_full, y_train_full)
    test_predictions = pipeline.predict(X_test)
    submission = pd.DataFrame({
        "PassengerId": test_df["PassengerId"],
        "Survived": test_predictions.astype(int),
    })
    submission.to_csv(output_path, index=False)
    print(f"\nWrote {len(submission)} predictions to {output_path}")
    return submission


if __name__ == "__main__":
    select_best_model()
    run_validation_analysis()
    write_submission()

