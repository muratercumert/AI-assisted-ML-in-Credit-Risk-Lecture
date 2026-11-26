# AI-Assisted Machine Learning in Credit Risk

An educational, end-to-end demonstration of a machine-learning workflow for
credit-risk analysis. Prepared for educational purposes.

The project walks through data preparation, exploratory analysis, chronological
train/test splitting, model comparison, and a human-reviewed scoring example.
It uses Python notebooks and scripts with LendingClub loan data accessed from
BigQuery. No row-level source dataset or trained model binaries are included.

## Project contents

| File | Purpose |
| --- | --- |
| `input_load.py` | Loads source or prepared data from BigQuery. |
| `data_processing.py` | Creates the target, selects application-time features, and makes a chronological split. |
| `main.py` | Runs preparation and writes the prepared data to BigQuery. |
| `explanatory_data_analysis.ipynb` | Explores the prepared data and target. |
| `credit_risk_model_development.ipynb` | Compares credit-risk classifiers and exports aggregate results and model artifacts. |
| `customer_test.ipynb` | Demonstrates scoring one test case and requesting optional Gemini commentary. |
| `Feature Analysis.xlsx` | Provides a feature dictionary and aggregate source-field summaries. |
| `Citi_Bank_Case_Study.pdf` | Case-study reading material. |
| `model_results/*.csv` | Aggregate model and feature summaries. |

## Requirements and data access

- Python 3.10 or later and the packages imported by the scripts and notebooks.
- Google Cloud authentication and authorized access to the BigQuery project and
  tables configured in the source files.
- A Gemini API key is needed only for the optional Gemini step in
  `customer_test.ipynb`.

The repository does not contain the source data. Review the data provider's
terms and your organization's privacy requirements before accessing or
processing any records. The optional Gemini workflow sends selected case
features to the configured Gemini service; use synthetic or appropriately
authorized and de-identified data only.

**Caution:** Running `main.py` writes the prepared dataset to the configured
BigQuery output table using a replace/truncate operation. Verify the project,
table, permissions, and consequences before running it.

## Educational-use disclaimer

This material is prepared for educational purposes only.
It is provided as-is, without guarantees of accuracy, completeness, fairness,
calibration, or regulatory compliance. It is not financial, legal, investment,
or lending advice; it is not a production-ready underwriting system and must
not be used to make or automate decisions about any individual. Model outputs
are illustrative and may be inaccurate, biased, or unsuitable for any
particular use. Any real-world application requires independent validation,
appropriate legal and data-governance review, and qualified human oversight.

## License and third-party material

Original project source code and documentation are licensed under the MIT
License; see [`LICENSE`](LICENSE). The spreadsheet and case-study PDF are
provided as separate educational materials and are not covered by the MIT
License. Third-party datasets, services, and other materials remain subject to
their own terms.
