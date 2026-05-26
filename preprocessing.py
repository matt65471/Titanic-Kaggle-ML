from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer # Allows you to apply different preprocesses to different columns
from sklearn.impute import SimpleImputer # fills in missing null values
from sklearn.preprocessing import StandardScaler, OneHotEncoder # Standard scaler standardizes numberic columns, OneHotEncoder for categorial
from sklearn.base import BaseEstimator, TransformerMixin
import pandas as pd
from sklearn.model_selection import cross_val_score, StratifiedKFold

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
    def fit(self, X, y = None):
        self.is_fitted_ = True
        return self
    
    def transform(self, X):
        X = X.copy()

        X["Cabin"] = X["Cabin"].notnull().astype(int)

        X["Cabin"] = (
                        ((X["Cabin"] == 0) & (X["Pclass"] == 1)) |
                        (X["Cabin"] == 1)
                    ).astype(int)

        return X

features = Pipeline ([
    ("fare_feature", FareFeatureEngineer()),
    ("cabin_feature", CabinFeatureEngineer())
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

preprocessing = ColumnTransformer ([
    ("num", numeric_pipeline, ["Age", "Fare", "SibSp", "Parch"]),
    ("cat", cat_pipeline, ["Embarked", "Pclass", "Sex", "Cabin"])
])

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(random_state=42),
    "KNN": KNeighborsClassifier(),
    "SVM": SVC()
}

X_train = train_df.drop(columns=["PassengerId", "Survived", "Name", "Ticket"])
y_train = train_df["Survived"]

X_test = test_df.drop(columns=["PassengerId", "Name", "Ticket"])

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
        ("preprocessing", preprocessing),
        ("model", model)
    ])

    scores = cross_val_score(
        full_pipeline,
        X_train,
        y_train,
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



from sklearn.model_selection import train_test_split

X = train_df.drop("Survived", axis=1)
y = train_df["Survived"]

X_train, X_val, y_train, y_val = train_test_split(
    X,
    y,
    test_size=0.2,
    stratify=y
)

full_pipeline = Pipeline([
    ("features", features),
    ("preprocessing", preprocessing),
    ("model", best_model)
])

full_pipeline.fit(X_train, y_train)
y_val_pred = full_pipeline.predict(X_val)

errors = X_val.copy()
errors["actual"] = y_val
errors["predicted"] = y_val_pred
errors["wrong"] = errors["actual"] != errors["predicted"]

wrong_rows = errors[errors["wrong"]]
print(wrong_rows.head())

print(X_val['Cabin'].isnull().sum())