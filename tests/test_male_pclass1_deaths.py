"""Tests for biased death predictions among male first-class passengers."""

from pathlib import Path

import pandas as pd
import pytest

from preprocessing import DEFAULT_MODEL, make_full_pipeline

ROOT = Path(__file__).resolve().parents[1]
TRAIN_PATH = ROOT / "titanic" / "train.csv"
TEST_PATH = ROOT / "titanic" / "test.csv"

# Training history: ~37% of male Pclass 1 survived (~63% died).
# Allow extra slack on test predictions, but flag extreme pessimism (e.g. 90%+ deaths).
MAX_DEATH_RATE_ABOVE_TRAIN = 0.15


def male_pclass1_death_stats(passenger_df: pd.DataFrame, survived: pd.Series) -> tuple[int, int, float]:
    """Return (count, predicted_deaths, predicted_death_rate) for male Pclass 1."""
    mask = (passenger_df["Sex"] == "male") & (passenger_df["Pclass"] == 1)
    n = int(mask.sum())
    if n == 0:
        return 0, 0, 0.0
    preds = survived.loc[mask] if isinstance(survived, pd.Series) else survived[mask.to_numpy()]
    deaths = int((preds == 0).sum())
    return n, deaths, deaths / n


def training_male_pclass1_death_rate(train_df: pd.DataFrame) -> float:
    mask = (train_df["Sex"] == "male") & (train_df["Pclass"] == 1)
    return float(1 - train_df.loc[mask, "Survived"].mean())


@pytest.fixture
def fitted_pipeline():
    train_df = pd.read_csv(TRAIN_PATH)
    X_train = train_df.drop(columns=["PassengerId", "Survived", "Ticket"])
    y_train = train_df["Survived"]
    pipeline = make_full_pipeline(DEFAULT_MODEL)
    pipeline.fit(X_train, y_train)
    return pipeline


def test_male_pclass1_predicted_deaths_not_too_high_on_test(fitted_pipeline):
    """Male 1st-class predicted death rate should not far exceed training history."""
    train_df = pd.read_csv(TRAIN_PATH)
    test_df = pd.read_csv(TEST_PATH)

    X_test = test_df.drop(columns=["PassengerId", "Ticket"])
    predictions = fitted_pipeline.predict(X_test)
    pred_series = pd.Series(predictions, index=test_df.index)

    train_death_rate = training_male_pclass1_death_rate(train_df)
    n, deaths, pred_death_rate = male_pclass1_death_stats(test_df, pred_series)
    max_allowed = train_death_rate + MAX_DEATH_RATE_ABOVE_TRAIN

    assert n > 0, "Expected male Pclass 1 passengers in test.csv"
    assert pred_death_rate <= max_allowed, (
        f"Too many male Pclass 1 passengers predicted to die: "
        f"{deaths}/{n} ({pred_death_rate:.1%}). "
        f"Training death rate was {train_death_rate:.1%}; "
        f"allowed up to {max_allowed:.1%}."
    )
