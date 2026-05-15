from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer # Allows you to apply different preprocesses to different columns
from sklearn.impute import SimpleImputer # fills in missing null values
from sklearn.preprocessing import StandardScaler, OneHotEncoder # Standard scaler standardizes numberic columns, OneHotEncoder for categorial
from sklearn.linear_model import LogisticRegression # Classification model
from sklearn.base import BaseEstimator, TransformerMixin

# Most likely we can get rid of name, passengerId, and cabin. Cabin is heavily correlated to Pclass and there are no Pclass null values.
# There are null values for Age, Fare, Cabin, and Embarked

# Categorial preprocess that uses most frequent to fill in Nans and OneHot to encode
# This will be used for sex and maybe others.
# Cabin, Embarked, Pclass
cat_preprocess = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# Age, Fare
num_preprocess = Pipeline([
    ("imputer", SimpleImputer(strategy="median"))
    ("encoder", StandardScaler())
])

# Cabin will be 1 if one exists. If it is null, we will make it 1 if it is pclass = 1 else we make it 0

class CabinFeatureEngineer(BaseEstimator, TransformerMixin):
    def fit(self, X, y = None):
        return self
    
    def transform(self, X):
        X = X.copy()

        X["Cabin"] = X["Cabin"].notnull().astype(int)

        X["Cabin"] = (X["Cabin"] == 0) & (X["Pclass"] == 1)

        return X

