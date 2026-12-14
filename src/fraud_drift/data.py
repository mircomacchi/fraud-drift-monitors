"""Load the BAF Base table, clean it and split it by month."""

from pathlib import Path

import duckdb
import pandas as pd

RAW = Path("data/raw/Base.csv")
DB = Path("data/fraud.duckdb")

TARGET = "fraud_bool"
CATEGORICAL = ["payment_type", "employment_status", "housing_status", "source", "device_os"]
# In these columns the dataset uses a negative number to say "missing".
# credit_risk_score is not in the list: there, negative values are real.
NEGATIVE_IS_MISSING = [
    "prev_address_months_count",
    "current_address_months_count",
    "bank_months_count",
    "session_length_in_minutes",
    "device_distinct_emails_8w",
    "intended_balcon_amount",
]
# month is the split variable, so the model must never see it.
NOT_FEATURES = [TARGET, "month", "application_id"]

TRAIN_MONTHS = (0, 1, 2, 3, 4)
THRESHOLD_MONTH = 5
TEST_MONTHS = (6, 7)


def build_database(raw: Path = RAW, db: Path = DB) -> None:
    """Write the raw CSV to a DuckDB table called applications, one row per application."""
    with duckdb.connect(str(db)) as con:
        con.execute("SET preserve_insertion_order = true")
        con.execute(
            "CREATE OR REPLACE TABLE applications AS "
            "SELECT row_number() OVER () AS application_id, * FROM read_csv(?)",
            [str(raw)],
        )


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Turn negative missing codes into NaN and text columns into categories."""
    df = df.copy()
    for col in NEGATIVE_IS_MISSING:
        df[col] = df[col].where(df[col] >= 0)
    for col in CATEGORICAL:
        df[col] = pd.Categorical(df[col], categories=sorted(df[col].unique()))
    return df


def load(db: Path = DB) -> pd.DataFrame:
    with duckdb.connect(str(db), read_only=True) as con:
        return clean(con.sql("SELECT * FROM applications ORDER BY application_id").df())


def features(df: pd.DataFrame) -> pd.DataFrame:
    return df.drop(columns=[c for c in NOT_FEATURES if c in df.columns])


def split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Train on months 0-4, set the threshold on month 5, test on months 6-7."""
    return (
        df[df["month"].isin(TRAIN_MONTHS)],
        df[df["month"] == THRESHOLD_MONTH],
        df[df["month"].isin(TEST_MONTHS)],
    )
