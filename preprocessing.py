from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer # Allows you to apply different preprocesses to different columns
from sklearn.impute import SimpleImputer # fills in missing null values
from sklearn.preprocessing import StandardScaler, OneHotEncoder # Standard scaler standardizes numberic columns, OneHotEncoder for categorial
from sklearn.base import BaseEstimator, TransformerMixin
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import cross_val_score, StratifiedKFold, GridSearchCV
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report
import matplotlib.pyplot as plt

# Model imports
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, HistGradientBoostingClassifier, VotingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC


train_df = pd.read_csv('./titanic/train.csv')
test_df = pd.read_csv('./titanic/test.csv')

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
    """Known deck letter when Cabin exists; Pclass-only profile when it does not.

    Sex is intentionally NOT used here so gender signal lives only in Sex/Title,
    avoiding duplicate gender features that over-confidently split male/female.
    """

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

        X["NoCabinProfile"] = self.WITH_CABIN_PROFILE
        X.loc[~has_cabin, "NoCabinProfile"] = (
            "Missing_" + X.loc[~has_cabin, "Pclass"].astype(int).astype(str)
        )
        return X


class TicketFeatureEngineer(BaseEstimator, TransformerMixin):
    """Group size from shared Ticket numbers (proxy for travelling together).

    Uses a stable count lookup so a family is counted consistently no matter how
    train/validation folds are split. If ``reference_counts`` is provided (e.g.
    counts over train+test features, which contain no labels), it is used as the
    lookup; otherwise counts are learned from the data seen at fit time.
    Tickets not in the lookup fall back to a group size of 1.
    """

    def __init__(self, reference_counts=None):
        self.reference_counts = reference_counts

    def fit(self, X, y=None):
        if self.reference_counts is not None:
            self.ticket_counts_ = self.reference_counts
        elif "Ticket" in X.columns:
            self.ticket_counts_ = X["Ticket"].value_counts()
        else:
            self.ticket_counts_ = None
        self.is_fitted_ = True
        return self

    def transform(self, X):
        X = X.copy()
        if "Ticket" in X.columns and self.ticket_counts_ is not None:
            counts = X["Ticket"].map(self.ticket_counts_)
            X["TicketGroupSize"] = counts.fillna(1).astype(int)
        else:
            X["TicketGroupSize"] = 1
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
    """Add an IsChild flag from (already-imputed) numeric Age.

    Numeric Age is kept as-is for the model; AgeGroup bins were dropped because
    they duplicated the age signal and hurt CV. IsChild keeps a sharp
    "children first" signal independent of Sex/Title.
    """

    CHILD_AGE = 14

    def fit(self, X, y=None):
        self.is_fitted_ = True
        return self

    def transform(self, X):
        X = X.copy()
        X["IsChild"] = (X["Age"] < self.CHILD_AGE).astype(int)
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

        # Sex x Pclass interaction (e.g. "female_3", "male_1") so the model can
        # bend the blunt male/female rule by class instead of applying it globally.
        X["SexPclass"] = X["Sex"].astype(str) + "_" + X["Pclass"].astype(int).astype(str)

        return X


class FamilySurvivalFeatureEngineer(BaseEstimator, TransformerMixin):
    """Leave-one-out family survival rate (leakage-safe).

    Families (grouped by Surname + Ticket) tended to share a fate, so the survival
    rate of a passenger's *other* family members is a strong predictor. The label
    y is used only at fit time:

    - Training rows exclude themselves from their group's rate (leave-one-out,
      detected by index), so a row never sees its own label.
    - Validation/test rows (indices not seen at fit) use the full training-group
      rate; relatives present in training contribute their known outcomes.
    - Passengers with no known family member fall back to the global base rate.

    Outputs: FamilySurvival (rate in [0, 1]) and HasFamilyInfo (1 if any known
    relative existed, else 0).
    """

    @staticmethod
    def _group_key(X):
        surname = X["Name"].astype(str).str.split(",").str[0].str.strip()
        ticket = X["Ticket"].astype(str).str.strip()
        return surname + "__" + ticket

    def fit(self, X, y=None):
        keys = self._group_key(X)
        yy = pd.Series(np.asarray(y), index=X.index)
        grouped = pd.DataFrame({"key": keys.values, "y": yy.values}).groupby("key")["y"]
        self.group_sum_ = grouped.sum()
        self.group_count_ = grouped.count()
        self.y_ = yy
        self.train_keys_ = pd.Series(keys.values, index=X.index)
        self.global_mean_ = float(yy.mean())
        self.is_fitted_ = True
        return self

    def transform(self, X):
        X = X.copy()
        keys = self._group_key(X)

        rates = np.empty(len(X), dtype=float)
        has_info = np.zeros(len(X), dtype=int)

        for pos, (idx, key) in enumerate(zip(X.index, keys.values)):
            if key in self.group_sum_.index:
                s = float(self.group_sum_.loc[key])
                c = int(self.group_count_.loc[key])
                # Leave-one-out only for rows present in the fitted training data.
                if idx in self.y_.index and self.train_keys_.get(idx) == key:
                    s -= float(self.y_.loc[idx])
                    c -= 1
                if c > 0:
                    rates[pos] = s / c
                    has_info[pos] = 1
                else:
                    rates[pos] = self.global_mean_
            else:
                rates[pos] = self.global_mean_

        X["FamilySurvival"] = rates
        X["HasFamilyInfo"] = has_info
        return X


class WomanChildGroupFeatureEngineer(BaseEstimator, TransformerMixin):
    """Leave-one-out Woman-Child-Group (WCG) survival rate (leakage-safe).

    Families largely lived or died together, and the fate of a group is best
    summarized by its *women and children* (men's survival was mostly individual).
    For each passenger we compute the survival rate of the OTHER women/children in
    their group, so even a man inherits "did the women & children in my family
    survive?" -- a strong, decisive signal versus the averaged FamilySurvival.

    Woman/child = Sex == 'female' OR Title == 'Master' (boys), extracted from Name
    so it does not depend on imputed Age. y is used only at fit time; training rows
    leave themselves out (by index). Groups with no known women/children fall back
    to the global base rate.

    ``group_by`` controls the grouping key: "surname_ticket", "surname", or
    "surname_fare".

    Outputs: WCGSurvival (rate in [0, 1]) and WCGKnown (1 if any known woman/child).
    """

    def __init__(self, group_by="surname_ticket"):
        self.group_by = group_by

    def _group_key(self, X):
        surname = X["Name"].astype(str).str.split(",").str[0].str.strip()
        if self.group_by == "surname":
            return surname
        if self.group_by == "surname_fare":
            fare = X["Fare"].astype(str).str.strip()
            return surname + "__" + fare
        ticket = X["Ticket"].astype(str).str.strip()
        return surname + "__" + ticket

    @staticmethod
    def _is_woman_or_child(X):
        title = X["Name"].astype(str).str.extract(r",\s*([^\.]+)\.", expand=False).str.strip()
        return (X["Sex"].astype(str) == "female") | (title == "Master")

    def fit(self, X, y=None):
        keys = self._group_key(X)
        wc = self._is_woman_or_child(X)
        yy = pd.Series(np.asarray(y), index=X.index)

        # Group survival computed over women + children only.
        df = pd.DataFrame(
            {"key": keys.values, "y": yy.values, "wc": wc.values}
        )
        wc_rows = df[df["wc"]]
        grouped = wc_rows.groupby("key")["y"]
        self.group_sum_ = grouped.sum()
        self.group_count_ = grouped.count()

        self.y_ = yy
        self.train_keys_ = pd.Series(keys.values, index=X.index)
        self.train_wc_ = pd.Series(wc.values, index=X.index)
        self.global_mean_ = float(yy.mean())
        self.is_fitted_ = True
        return self

    def transform(self, X):
        X = X.copy()
        keys = self._group_key(X)

        rates = np.empty(len(X), dtype=float)
        known = np.zeros(len(X), dtype=int)

        for pos, (idx, key) in enumerate(zip(X.index, keys.values)):
            if key in self.group_sum_.index:
                s = float(self.group_sum_.loc[key])
                c = int(self.group_count_.loc[key])
                # Leave-one-out: a training woman/child must not count herself.
                if (
                    idx in self.y_.index
                    and self.train_keys_.get(idx) == key
                    and bool(self.train_wc_.get(idx))
                ):
                    s -= float(self.y_.loc[idx])
                    c -= 1
                if c > 0:
                    rates[pos] = s / c
                    known[pos] = 1
                else:
                    rates[pos] = self.global_mean_
            else:
                rates[pos] = self.global_mean_

        X["WCGSurvival"] = rates
        X["WCGKnown"] = known
        return X

# Ticket counts over train + test FEATURES (no labels used -> no target leakage),
# so a shared ticket maps to the same group size in every CV fold and at predict time.
COMBINED_TICKET_COUNTS = pd.concat(
    [train_df["Ticket"], test_df["Ticket"]], ignore_index=True
).value_counts()

features = Pipeline([
    ("fare_feature", FareFeatureEngineer()),
    ("deck_feature", DeckFeatureEngineer()),
    ("family_feature", FamilyFeatureEngineer()),
    ("ticket_feature", TicketFeatureEngineer(reference_counts=COMBINED_TICKET_COUNTS)),
    ("wcg_survival", WomanChildGroupFeatureEngineer(group_by="surname_ticket")),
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
    ("num", numeric_pipeline, ["Fare", "FarePerPerson", "FamilySize", "TicketGroupSize", "HasCabin", "Age", "IsChild", "WCGSurvival", "WCGKnown"]),
    ("cat", cat_pipeline, [
        "Embarked", "Pclass", "Deck", "NoCabinProfile", "Title", "Sex", "SexPclass"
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
    max_depth=3,
    min_samples_leaf=5,
    min_samples_split=10,
    random_state=42
),
    "Gradient Boosting": GradientBoostingClassifier(
    n_estimators=100,
    learning_rate=0.03,
    max_depth=3,
    min_samples_leaf=5,
    random_state=42
),
    "KNN": KNeighborsClassifier(),
    "SVM": SVC(),
}

# Soft-voting ensemble of the three strongest, most-diverse models. SVM needs
# probability=True so soft voting can average predicted probabilities. The shared
# feature pipeline is applied once (the ensemble only replaces the final estimator).
ENSEMBLE_MODEL = VotingClassifier(
    estimators=[
        ("lr", LogisticRegression(max_iter=1000)),
        ("rf", RandomForestClassifier(
            n_estimators=300, max_depth=3, min_samples_leaf=5,
            min_samples_split=10, random_state=42,
        )),
    ],
    voting="soft",
)
models["Voting Ensemble"] = ENSEMBLE_MODEL

def make_full_pipeline(model):
    return Pipeline([
        ("features", features),
        ("title_feature", TitleFeatureEngineer()),
        ("age_feature", age_pipeline),
        ("preprocessing", preprocessing),
        ("model", model),
    ])


DEFAULT_MODEL = LogisticRegression(max_iter=1000)


# Hyperparameter grids for GridSearchCV. Keys are prefixed with "model__" because
# the estimator is the step named "model" inside the full pipeline.
PARAM_GRIDS = {
    "Logistic Regression": {
        "estimator": LogisticRegression(max_iter=5000),
        "param_grid": {
            # penalty defaults to l2; setting it explicitly is deprecated in
            # sklearn >=1.8, so we tune C / solver / class_weight instead.
            "model__C": [0.01, 0.1, 0.5, 1.0, 2.0, 5.0],
            "model__solver": ["lbfgs", "liblinear"],
            "model__class_weight": [None, "balanced"],
        },
    },
    "Random Forest": {
        "estimator": RandomForestClassifier(random_state=42),
        "param_grid": {
            "model__n_estimators": [200, 400],
            "model__max_depth": [3, 5, 7, None],
            "model__min_samples_leaf": [1, 5, 10],
            "model__min_samples_split": [2, 10],
        },
    },
    "Gradient Boosting": {
        "estimator": GradientBoostingClassifier(random_state=42),
        "param_grid": {
            "model__n_estimators": [100, 200, 400],
            "model__learning_rate": [0.01, 0.03, 0.1],
            "model__max_depth": [2, 3],
            "model__min_samples_leaf": [1, 5, 10],
        },
    },
}


def tune_hyperparameters(model_name="Logistic Regression", verbose=True):
    """Run GridSearchCV over the full pipeline for one model in PARAM_GRIDS.

    Returns the fitted GridSearchCV. Use ``.best_estimator_`` as a model-ready
    pipeline or read ``.best_params_`` to update the model definitions above.
    """
    if model_name not in PARAM_GRIDS:
        raise ValueError(
            f"No grid for {model_name!r}. Options: {list(PARAM_GRIDS)}"
        )

    spec = PARAM_GRIDS[model_name]
    pipeline = make_full_pipeline(spec["estimator"])
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    search = GridSearchCV(
        pipeline,
        param_grid=spec["param_grid"],
        cv=cv,
        scoring="accuracy",
        n_jobs=-1,
        refit=True,
    )
    search.fit(X_cv, y_cv)

    if verbose:
        print(f"\nGridSearchCV for {model_name}")
        print(f"  Best CV accuracy: {search.best_score_:.4f}")
        print("  Best params:")
        for param, value in search.best_params_.items():
            print(f"    {param} = {value}")

    return search


def build_tuned_ensemble(verbose=True):
    """Tune Logistic Regression and Random Forest, then build a soft-voting
    ensemble using their best estimators alongside SVM and Gradient Boosting.

    Returns a VotingClassifier ready to drop into make_full_pipeline / write_submission.
    """
    lr_search = tune_hyperparameters("Logistic Regression", verbose=verbose)
    rf_search = tune_hyperparameters("Random Forest", verbose=verbose)

    tuned_lr = lr_search.best_estimator_.named_steps["model"]
    tuned_rf = rf_search.best_estimator_.named_steps["model"]

    ensemble = VotingClassifier(
        estimators=[
            ("lr", tuned_lr),
            ("rf", tuned_rf),
        ],
        voting="soft",
    )
    if verbose:
        print("\nBuilt tuned soft-voting ensemble (LR + RF).")
    return ensemble


# Keep Ticket so TicketFeatureEngineer can compute group size; ColumnTransformer
# ignores columns not listed in its transformers, so Ticket itself is never fed to the model.
X_cv = train_df.drop(columns=["PassengerId", "Survived"])
y_cv = train_df["Survived"]

X_test = test_df.drop(columns=["PassengerId"])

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


def save_confusion_matrix(
    y_true,
    y_pred,
    output_path="./titanic/confusion_matrix.png",
):
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()

    print("\nConfusion matrix (rows=actual, cols=predicted):")
    print("                    Pred died   Pred survived")
    print(f"  Actual died         {tn:6d}        {fp:6d}")
    print(f"  Actual survived     {fn:6d}        {tp:6d}")
    print("\nClassification report:")
    print(classification_report(y_true, y_pred, target_names=["Died", "Survived"]))

    fig, ax = plt.subplots(figsize=(6, 5))
    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Died (0)", "Survived (1)"],
    )
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title("Validation confusion matrix")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"Saved confusion matrix plot to {output_path}")


def _cabin_missing_label(series: pd.Series) -> pd.Series:
    return series.isna().map({True: "Cabin NaN", False: "Cabin present"})


def print_error_analysis(errors: pd.DataFrame, output_dir: str = "./titanic"):
    """
    Summarize false positives and false negatives, grouped by whether Cabin is NaN.
    """
    errors = errors.copy()
    errors["cabin_status"] = _cabin_missing_label(errors["Cabin"])

    false_positives = errors[
        (errors["actual"] == 0) & (errors["predicted"] == 1)
    ]
    false_negatives = errors[
        (errors["actual"] == 1) & (errors["predicted"] == 0)
    ]

    def counts_by_cabin(df: pd.DataFrame, label: str) -> pd.Series:
        if len(df) == 0:
            return pd.Series(dtype=int)
        return df.groupby("cabin_status", observed=True).size()

    fp_counts = counts_by_cabin(false_positives, "FP")
    fn_counts = counts_by_cabin(false_negatives, "FN")

    print("\n" + "=" * 60)
    print("ERROR ANALYSIS (validation set)")
    print("=" * 60)
    print(
        f"\nTotal errors: {(errors['wrong']).sum()} / {len(errors)} "
        f"({errors['wrong'].mean():.1%})"
    )
    print(f"False positives (predicted survived, died): {len(false_positives)}")
    print(f"False negatives (predicted died, survived): {len(false_negatives)}")

    print("\n--- False positives by Cabin ---")
    if len(fp_counts) == 0:
        print("  (none)")
    else:
        for status, count in fp_counts.items():
            pct = 100 * count / len(false_positives)
            print(f"  {status}: {count} ({pct:.1f}% of FP)")
        print(fp_counts.to_string(header=["count"]))

    print("\n--- False negatives by Cabin ---")
    if len(fn_counts) == 0:
        print("  (none)")
    else:
        for status, count in fn_counts.items():
            pct = 100 * count / len(false_negatives)
            print(f"  {status}: {count} ({pct:.1f}% of FN)")
        print(fn_counts.to_string(header=["count"]))

    print("\n--- Combined: error type x cabin status ---")
    error_rows = pd.concat(
        [
            false_positives.assign(error_type="False positive"),
            false_negatives.assign(error_type="False negative"),
        ]
    )
    if len(error_rows) > 0:
        combined = (
            error_rows.groupby(["error_type", "cabin_status"], observed=True)
            .size()
            .unstack(fill_value=0)
        )
        print(combined.to_string())
        print("\nRow totals:")
        print(combined.sum(axis=1).to_string())

    print("\n--- False positives: Cabin NaN, by Pclass & Sex ---")
    fp_nan = false_positives[false_positives["Cabin"].isna()]
    if len(fp_nan) == 0:
        print("  (none)")
    else:
        print(fp_nan.groupby(["Pclass", "Sex"], observed=True).size().to_string())

    print("\n--- False negatives: Cabin NaN, by Pclass & Sex ---")
    fn_nan = false_negatives[false_negatives["Cabin"].isna()]
    if len(fn_nan) == 0:
        print("  (none)")
    else:
        print(fn_nan.groupby(["Pclass", "Sex"], observed=True).size().to_string())

    display_cols = [
        "PassengerId", "Pclass", "Sex", "Age", "Fare", "Cabin",
        "Embarked", "actual", "predicted", "cabin_status",
    ]
    display_cols = [c for c in display_cols if c in errors.columns]

    print("\n--- False positive rows (all) ---")
    print(false_positives[display_cols].to_string(index=False))

    print("\n--- False negative rows (all) ---")
    print(false_negatives[display_cols].to_string(index=False))

    count = false_negatives[(false_negatives["Sex"] == "male") & (false_negatives["Pclass"] == 2)].shape[0]
    print("Count is ", count)

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    false_positives[display_cols].to_csv(out / "false_positives.csv", index=False)
    false_negatives[display_cols].to_csv(out / "false_negatives.csv", index=False)
    combined_summary = (
        error_rows.groupby(["error_type", "cabin_status"], observed=True)
        .size()
        .reset_index(name="count")
    )
    combined_summary.to_csv(out / "error_counts_by_cabin.csv", index=False)
    print(f"\nSaved error tables to {out}/")
    print("  false_positives.csv, false_negatives.csv, error_counts_by_cabin.csv")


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

    print("Custom stats")
    predicted = X_val.copy()
    predicted["predicted"] = y_val_pred

    print("Predicted survival rate by Pclass:")
    print(predicted.groupby("Pclass")["predicted"].mean().to_string())

    save_confusion_matrix(y_val, y_val_pred)

    errors = X_val.copy()
    errors["actual"] = y_val.values
    errors["predicted"] = y_val_pred
    errors["wrong"] = errors["actual"] != errors["predicted"]

    print_error_analysis(errors)


def write_submission(model=None, output_path="./titanic/submission.csv"):
    model = model if model is not None else best_model
    pipeline = make_full_pipeline(model)
    X_train_full = train_df.drop(columns=["PassengerId", "Survived"])
    y_train_full = train_df["Survived"]

    # Cross-validate the exact model being submitted so we have a CV estimate
    # for the submission itself (not just the per-model comparison).
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(pipeline, X_train_full, y_train_full, cv=cv, scoring="accuracy")
    print(f"Submission model CV accuracy: {scores.mean():.4f} +/- {scores.std():.4f}")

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
    # Tune LR and RF, then build the soft-voting ensemble from their best params.
    tuned_ensemble = build_tuned_ensemble()
    #run_validation_analysis()
    write_submission(model=tuned_ensemble)

