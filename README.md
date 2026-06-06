# Titanic-Kaggle-ML

Machine learning pipeline for the Kaggle Titanic competition — predicting which
passengers survived the disaster.

## Overview

The project is built around a single scikit-learn `Pipeline` that combines custom
feature engineering with model selection, hyperparameter tuning, and an ensemble.
Everything lives in `preprocessing.py`; `main.py` is a small scratch script for
quick data inspection.

Best confirmed Kaggle public leaderboard score: **~0.804** (tuned Logistic
Regression + Random Forest soft-voting ensemble). Cross-validation accuracy sits
around **0.84–0.85**.

## Pipeline

`make_full_pipeline(model)` chains:

1. **`features`** — custom feature engineering (see below)
2. **`TitleFeatureEngineer`** — extracts and normalizes passenger titles
3. **`age_pipeline`** — imputes `Age` and derives an `IsChild` flag
4. **`preprocessing`** — `ColumnTransformer` (median impute + scale numerics;
   most-frequent impute + one-hot encode categoricals)
5. **`model`** — the estimator

## Feature engineering

| Feature | Description |
|---------|-------------|
| `Fare` | Missing fares filled with the median fare for the passenger's `Pclass` since fare is correlated with PClass |
| `FarePerPerson` | `Fare` divided by family size |
| `FamilySize` | `SibSp + Parch + 1` |
| `TicketGroupSize` | Passengers sharing a ticket (counted over train+test features, no labels) |
| `Deck` | First letter of `Cabin`; placeholder when missing |
| `HasCabin` | Whether a cabin was recorded. If a cabin was recorded, it most likely means the person is pclass 1 |
| `NoCabinProfile` | `Pclass` profile for passengers with no cabin, meaning if they have no cabin they are labeled with their class |
| `Title` | Extracted from `Name` (`Mlle`/`Ms`→`Miss`, `Mme`→`Mrs`) |
| `SexPclass` | `Sex × Pclass` interaction (e.g. `female_3`) |
| `Age` | Imputed by median per `Sex` × `Pclass` × `Title` since using other factors (like SibSp/Parch) is unreliable |
| `IsChild` | `Age < 14` |
| `FamilySurvival` | Leave-one-out survival rate of a passenger's family (surname + ticket) |

`HistGradientBoostingClassifier` is imported but not used; `FamilySurvivalFeatureEngineer`
and `WomanChildGroupFeatureEngineer` (an experimental Woman-Child-Group feature)
are both defined, but only `FamilySurvival` is wired into the active pipeline.

## Models and selection

- Candidate models: Logistic Regression, Decision Tree, Random Forest,
  Gradient Boosting, KNN, SVM, and a soft-voting ensemble.
- `select_best_model()` ranks them by 5-fold `StratifiedKFold` accuracy.
- `tune_hyperparameters(name)` runs `GridSearchCV` over the full pipeline using
  the grids in `PARAM_GRIDS` (Logistic Regression, Random Forest, Gradient Boosting).
- `build_tuned_ensemble()` tunes Logistic Regression and Random Forest, then
  combines their best estimators in a soft-voting `VotingClassifier`.

## Evaluation

- `run_validation_analysis()` — holdout split, confusion matrix
  (`titanic/confusion_matrix.png`), and an error breakdown by cabin status,
  `Pclass`, and `Sex` (`titanic/false_positives.csv`, `false_negatives.csv`,
  `error_counts_by_cabin.csv`).
- `write_submission()` — cross-validates the chosen model, fits on the full
  training set, and writes `titanic/submission.csv` in Kaggle format
  (`PassengerId,Survived`).

## Usage

```bash
pip install -r requirements.txt
python preprocessing.py        # tune, evaluate, and write titanic/submission.csv
```

Place the Kaggle data in `titanic/train.csv` and `titanic/test.csv`.

## Tests

```bash
pytest tests/
```

`tests/test_male_pclass1_deaths.py` guards against the model over-predicting death
for first-class men relative to the training base rate.

## Key findings & lessons

- **Sex/title dominate.** `Title_Mr` alone is ~50% of model importance; class is
  secondary. The hardest, largely irreducible errors are 1st-class men (~37%
  survival) and 3rd-class women (~50% survival).
- **`Sex × Pclass` interaction** gave a real, reliable gain (helped the linear model
  represent class-conditional gender).
- **Family survival** was the strongest engineered
  feature that held up on the leaderboard.
-- A main issue was that the model was overfitting by gender. This meant that there most
   if not all false negatives were males and false positives were females. Often times the 
   males were pclass 1 or young, explaining their survival as not being just pure chance.
   This was the case for females too. To fix this, I implemented 2 key features. The first one was
   Sex x Pclass since it assigned something extra to gender so that the model would understand
   that the survival rates based on Sex differ heavily based on Pclass. The second feature was
   FamilySurvival since it checks if relatives survived. The limit to this is that it uses the 
   training data to see if their relatives survived or not, so if a family only appears in 
   the test data, it doesn't help.
