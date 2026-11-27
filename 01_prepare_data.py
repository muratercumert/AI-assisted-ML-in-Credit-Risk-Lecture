"""Prepare the final BigQuery table, then direct the user to model development.

Execution order:
1. ``input_load.load_table`` loads the raw LendingClub table.
2. ``data_processing.prepare_data`` applies preprocessing and the chronological
   split, then ``save_prepared_data`` writes the final table.
3. Open and run ``03_credit_risk_model_development.ipynb`` for model comparisons.
"""

from data_processing import TABLE_ID, prepare_data, save_prepared_data
from input_load import load_table


def prepare_final_table() -> str:
    """Load raw data, process it, save it, and return the output table ID."""
    # Step 1: trigger input_load to load the raw LendingClub table.
    raw_data = load_table(TABLE_ID)

    # Step 2: trigger data_processing and save the final prepared table.
    processed = prepare_data(data=raw_data)
    return save_prepared_data(processed)


def main() -> None:
    output_table_id = prepare_final_table()
    print(f"Saved prepared data to BigQuery: {output_table_id}")

    # Run 03_credit_risk_model_development.ipynb. It loads the final table and
    # performs WOE/IV, Gini selection, hyperparameter tuning, and test evaluation.
    print("Next: open and run 03_credit_risk_model_development.ipynb")


if __name__ == "__main__":
    main()
