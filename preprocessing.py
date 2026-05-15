from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer # Allows you to apply different preprocesses to different columns
from sklearn.impute import SimpleImputer # fills in missing null values
from sklearn.preprocessing import StandardScaler, OneHotEncoder # Standard scaler standardizes numberic columns, OneHotEncoder for categorial
from sklearn.linear_model import LogisticRegression # Classification model

# Most likely we can get rid of name and passengerId
# There are null values for Age, Fare, Cabin, and Embarked

# Categorial preprocess that uses most frequent to fill in Nans and OneHot to encode
# This will be used for sex and maybe others.
cat_preprocess = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

num_preprocess = Pipeline([
    ("imputer", )
    ("encoder", StandardScaler())
])