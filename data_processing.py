"""Prepare LendingClub BigQuery data for an educational credit-risk model.

This module converts the LendingClub loan table into a clean, chronological
train/test dataset suitable for a first credit-risk model. It uses pandas and
does not train or evaluate a model.

Run the module directly to load the complete BigQuery table and print a short
summary, then save the unencoded dataset to BigQuery. Import it and call
``prepare_data()`` to obtain the prepared objects. You may instead pass a local
pandas DataFrame to ``prepare_data(data=frame)``.

Detailed processing flow
------------------------
1. Load the source data
   - By default, ``prepare_data`` calls ``load_table`` for ``TABLE_ID`` without
     a row limit.
   - Alternatively, it makes a copy of a caller-provided DataFrame.
   - The source must contain ``loan_status`` and ``issue_d``.

2. Validate preprocessing settings
   - ``max_missing_fraction`` must be at least zero and below one.
   - ``test_fraction`` must be strictly between zero and one.

3. Create the binary outcome
   - Normalize ``loan_status`` to lower-case text and remove surrounding spaces.
   - Map statuses containing ``"Fully Paid"`` to 0.
   - Map ``"Charged Off"`` and ``"Default"`` to 1.
   - Remove all other or ambiguous statuses because they cannot be assigned
     reliably to one of the two classes.

4. Remove duplicate loans
   - When the source has an ``id`` column, keep only the first row for each loan
     ID. This prevents the same listing from appearing more than once.

5. Parse dates and split chronologically
   - Convert ``issue_d`` month strings such as ``Dec-2018`` to dates.
   - Remove rows for which no valid issue date can be parsed.
   - Sort unique issue dates and select a cut point that reserves approximately
     ``TEST_FRACTION`` of the timeline for testing.
   - Assign earlier loans to the training partition and later loans to the test
     partition. No target or feature statistics are learned before this split.

6. Build the application-time feature set
   - Use the configured numeric and categorical fields, plus a FICO score.
   - Exclude fields that describe later loan performance, collections,
     post-default activity, current status, or future credit pulls.
   - When both FICO bounds are available, calculate
     ``fico_score = (fico_range_low + fico_range_high) / 2``.
   - Keep only candidate columns present in both partitions.

7. Standardize data types
   - Convert numeric fields to numbers; values that cannot be converted become
     missing.
   - Trim categorical text and convert blank strings to missing values.

8. Apply the training-only missingness threshold
   - Calculate each candidate column's missing fraction using training rows only.
   - Drop any column whose training missing fraction is greater than
     ``max_missing_fraction``. The default threshold is 10%.
   - Report the dropped names in ``missingness_dropped``.

9. Preserve remaining missing values
   - Retain missing numeric and categorical values after the missingness
     threshold. No imputation is performed.

10. Keep categorical fields as strings
    - The one-hot encoding helper remains available in this module, but is not
     applied during preprocessing or when saving the BigQuery table.

11. Return and persist results
    - ``X_train`` and ``X_test`` are pandas DataFrames with missing values
      preserved and categorical values left as strings.
    - ``y_train`` and ``y_test`` are binary pandas Series (0 or 1).
    - Running the module combines both partitions, adds ``target`` and ``split``
     columns, and replaces the configured output table in BigQuery.
    - The final table's column names are printed after upload.
    - ``feature_names`` lists original predictors retained.
    - ``missingness_dropped`` lists original predictors removed for missingness.
    - ``split_date`` identifies the first test-month boundary.
    - ``target_counts`` summarizes class counts in each partition.

The target encoding is 0 = Fully Paid and 1 = Charged Off/Default.
"""

from __future__ import annotations

import time
from typing import Any

import pandas as pd
from google.cloud import bigquery

from input_load import load_table

PROJECT_ID = "project-1c6122b2-e9b4-4f41-bfd"
TABLE_ID = f"{PROJECT_ID}.p2p.accepted_2007_to_2018Q4"
OUTPUT_TABLE_ID = f"{PROJECT_ID}.p2p.sgh_data_preprocessed"
TARGET_COLUMN = "loan_status"
DATE_COLUMN = "issue_d"
MAX_MISSING_FRACTION = 0.10
TEST_FRACTION = 0.20

# These are application-time variables suitable for a simple baseline. Fields
# describing payments, collections after default, current loan status, or later
# credit pulls are deliberately not included because they leak the outcome.
NUMERIC_FEATURES = [
    "loan_amnt",
    "int_rate",
    "installment",
    "annual_inc",
    "dti",
    "delinq_2yrs",
    "inq_last_6mths",
    "open_acc",
    "pub_rec",
    "revol_bal",
    "revol_util",
    "total_acc",
    "acc_now_delinq",
    "collections_12_mths_ex_med",
    "pub_rec_bankruptcies",
    "tax_liens",
    "mort_acc",
    "num_accts_ever_120_pd",
    "tot_cur_bal",
    "total_rev_hi_lim",
]
CATEGORICAL_FEATURES = [
    "term",
    "grade",
    "emp_length",
    "home_ownership",
    "verification_status",
    "purpose",
    "initial_list_status",
    "application_type",
]
FICO_SOURCE_COLUMNS = ["fico_range_low", "fico_range_high"]


def _parse_issue_date(values: pd.Series) -> pd.Series:
    """Parse LendingClub month strings (for example, 'Dec-2018') as dates."""
    parsed = pd.to_datetime(values, format="%b-%Y", errors="coerce")
    remaining = parsed.isna() & values.notna()
    if remaining.any():
        parsed.loc[remaining] = pd.to_datetime(
            values.loc[remaining], errors="coerce"
        )
    return parsed


def _make_target(status: pd.Series) -> pd.Series:
    """Map completed statuses to 0=paid and 1=charged off/default."""
    normalized = status.astype("string").str.strip().str.lower()
    target = pd.Series(pd.NA, index=status.index, dtype="Int64")

    paid = normalized.str.contains("fully paid", na=False)
    defaulted = (
        normalized.str.contains("charged off", na=False)
        | normalized.eq("default").fillna(False)
    )
    target.loc[paid] = 0
    target.loc[defaulted] = 1
    return target


def _add_fico_score(frame: pd.DataFrame) -> pd.DataFrame:
    """Create one representative FICO score from the reported range bounds."""
    result = frame.copy()
    present = [name for name in FICO_SOURCE_COLUMNS if name in result.columns]
    if len(present) == 2:
        low = pd.to_numeric(result["fico_range_low"], errors="coerce")
        high = pd.to_numeric(result["fico_range_high"], errors="coerce")
        result["fico_score"] = (low + high) / 2
    return result


def _encode_with_training_categories(
    x_train: pd.DataFrame, x_test: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One-hot encode categories using training columns for both datasets."""
    categorical = [
        column
        for column in CATEGORICAL_FEATURES
        if column in x_train.columns
    ]
    train_encoded = pd.get_dummies(
        x_train, columns=categorical, dtype="int8"
    )
    test_encoded = pd.get_dummies(
        x_test, columns=categorical, dtype="int8"
    )
    test_encoded = test_encoded.reindex(
        columns=train_encoded.columns, fill_value=0
    )
    return train_encoded, test_encoded


def prepare_data(
    data: pd.DataFrame | None = None,
    *,
    table_id: str = TABLE_ID,
    max_missing_fraction: float = MAX_MISSING_FRACTION,
    test_fraction: float = TEST_FRACTION,
) -> dict[str, Any]:
    """Load and preprocess all rows, or preprocess a supplied DataFrame.

    Args:
        data: Optional local DataFrame; when omitted, load the entire BigQuery
            table through ``load_table`` (which has no row limit by default).
        table_id: Fully qualified BigQuery table ID used when data is omitted.
        max_missing_fraction: Drop candidate features with a larger missing
            fraction in the training partition.
        test_fraction: Fraction of the timeline assigned to the later test set.

    Returns:
        A dictionary containing X_train, X_test, y_train, y_test,
        feature_names, missingness_dropped, split_date, and target_counts.
    """
    if not 0 <= max_missing_fraction < 1:
        raise ValueError("max_missing_fraction must be at least 0 and less than 1")
    if not 0 < test_fraction < 1:
        raise ValueError("test_fraction must be greater than 0 and less than 1")

    # 1. Load every row. The BigQuery loader is called without a row limit.
    frame = load_table(table_id) if data is None else data.copy()
    if frame.empty:
        raise ValueError("The source dataset contains no rows")
    required = {TARGET_COLUMN, DATE_COLUMN}
    missing_required = required.difference(frame.columns)
    if missing_required:
        raise ValueError(
            f"Dataset is missing required columns: {sorted(missing_required)}"
        )

    # 2. Keep only completed outcomes with an unambiguous binary label.
    frame["target"] = _make_target(frame[TARGET_COLUMN])
    frame = frame.loc[frame["target"].notna()].copy()
    if frame.empty:
        raise ValueError(
            "No completed outcomes found; check the loan_status values"
        )
    frame["target"] = frame["target"].astype("int8")

    # 3. Remove duplicate listings by LendingClub loan ID, if available.
    if "id" in frame.columns:
        frame = frame.drop_duplicates(subset="id", keep="first")

    # 4. Parse issue month and split chronologically before fitting any
    #    encoding values.
    frame["_issue_date"] = _parse_issue_date(frame[DATE_COLUMN])
    frame = frame.loc[frame["_issue_date"].notna()].copy()
    if frame.empty:
        raise ValueError("No rows have a valid issue_d date")
    unique_dates = frame["_issue_date"].drop_duplicates().sort_values()
    split_position = int(len(unique_dates) * (1 - test_fraction))
    split_position = min(max(split_position, 1), len(unique_dates) - 1)
    split_date = unique_dates.iloc[split_position]
    train = frame.loc[frame["_issue_date"] < split_date].copy()
    test = frame.loc[frame["_issue_date"] >= split_date].copy()
    if train.empty or test.empty:
        raise ValueError("The chronological split produced an empty partition")

    # 5-6. Construct the compact, application-time feature set. FICO is the
    #      midpoint of the reported range; DTI is already provided by LendingClub.
    train = _add_fico_score(train)
    test = _add_fico_score(test)
    candidates = [
        name
        for name in NUMERIC_FEATURES + CATEGORICAL_FEATURES + ["fico_score"]
        if name in train.columns and name in test.columns
    ]
    if not candidates:
        raise ValueError("None of the configured predictor columns are present")

    x_train = train[candidates].copy()
    x_test = test[candidates].copy()
    y_train = train["target"].copy()
    y_test = test["target"].copy()

    numeric = [name for name in NUMERIC_FEATURES + ["fico_score"] if name in candidates]
    categorical = [name for name in CATEGORICAL_FEATURES if name in candidates]
    for column in numeric:
        x_train[column] = pd.to_numeric(x_train[column], errors="coerce")
        x_test[column] = pd.to_numeric(x_test[column], errors="coerce")
    for column in categorical:
        x_train[column] = x_train[column].astype("string").str.strip()
        x_test[column] = x_test[column].astype("string").str.strip()
        x_train[column] = x_train[column].replace("", pd.NA)
        x_test[column] = x_test[column].replace("", pd.NA)

    # The 10% missingness rule is measured on training data only.
    missing_fraction = x_train.isna().mean()
    missingness_dropped = missing_fraction[
        missing_fraction > max_missing_fraction
    ].index.tolist()
    retained = [
        column for column in candidates if column not in missingness_dropped
    ]
    x_train = x_train[retained].copy()
    x_test = x_test[retained].copy()
    numeric = [column for column in numeric if column in retained]
    categorical = [column for column in categorical if column in retained]

    # Missing values are preserved in retained columns; no imputation is applied.

    if x_train.empty or x_test.empty:
        raise ValueError("No usable predictor columns remain after preprocessing")

    # 7. Return concise target counts so class imbalance can be reviewed.
    target_counts = pd.DataFrame(
        {
            "train": y_train.value_counts().sort_index(),
            "test": y_test.value_counts().sort_index(),
        }
    ).fillna(0).astype("int64")

    return {
        "X_train": x_train,
        "X_test": x_test,
        "y_train": y_train,
        "y_test": y_test,
        "issue_dates_train": train["_issue_date"].copy(),
        "issue_dates_test": test["_issue_date"].copy(),
        "feature_names": retained,
        "missingness_dropped": missingness_dropped,
        "split_date": split_date,
        "target_counts": target_counts,
    }


def _combine_partitions(processed: dict[str, Any]) -> pd.DataFrame:
    """Combine the unencoded train and test partitions for BigQuery storage."""
    train = processed["X_train"].copy()
    train["target"] = processed["y_train"]
    train["split"] = "train"
    train["issue_d"] = processed["issue_dates_train"]

    test = processed["X_test"].copy()
    test["target"] = processed["y_test"]
    test["split"] = "test"
    test["issue_d"] = processed["issue_dates_test"]

    return pd.concat([train, test], axis=0).reset_index(drop=True)


def save_prepared_data(
    processed: dict[str, Any], table_id: str = OUTPUT_TABLE_ID
) -> str:
    """Replace a BigQuery table with the combined, unencoded prepared data."""
    prepared_table = _combine_partitions(processed)
    client = bigquery.Client(project=PROJECT_ID)
    job_config = bigquery.LoadJobConfig(
        write_disposition=bigquery.WriteDisposition.WRITE_TRUNCATE
    )
    client.load_table_from_dataframe(
        prepared_table,
        table_id,
        job_config=job_config,
    ).result()
    return table_id


def calculate_elapsed_time(start_time: float) -> float:
    """Return elapsed wall-clock duration from a ``perf_counter`` start value."""
    return time.perf_counter() - start_time


if __name__ == "__main__":
    start_time = time.perf_counter()
    processed = prepare_data()
    print(f"Training rows: {len(processed['X_train']):,}")
    print(f"Test rows: {len(processed['X_test']):,}")
    print(f"Time split starts: {processed['split_date']:%Y-%m}")
    print(f"Predictors retained (maximum 30): {len(processed['feature_names'])}")
    print(f"Features dropped for >10% missingness: {processed['missingness_dropped']}")
    print("Target counts (0=Fully Paid, 1=Charged Off/Default):")
    print(processed["target_counts"])
    output_table_id = save_prepared_data(processed)
    print(f"Saved prepared data to BigQuery: {output_table_id}")
    print(f"Final columns: {list(_combine_partitions(processed).columns)}")
    print(f"Total processing and upload time: {calculate_elapsed_time(start_time):.2f} seconds")
