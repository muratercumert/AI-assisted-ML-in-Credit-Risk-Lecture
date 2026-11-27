# AI-Assisted Machine Learning in Credit Risk

An educational, end-to-end demonstration of a machine-learning workflow for
credit-risk analysis. Prepared for educational purposes.

The project walks through data preparation, exploratory analysis, chronological
train/test splitting, model comparison, and a human-reviewed scoring example.
It uses Python notebooks and scripts with LendingClub loan data accessed from
BigQuery. No row-level source dataset or trained model binaries are included.

## Run the project

The numbered files show the recommended workflow order. The first script
prepares the BigQuery table; the notebooks then explore the data, train models,
and optionally score a test case.

### 1. Set up Python

Use Python 3.10 or later. From the repository root, create and activate a
virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

On Windows PowerShell, activate it with `.venv\Scripts\Activate.ps1`.

Install the packages needed for data preparation, analysis, and model training:

```bash
python -m pip install pandas numpy matplotlib seaborn scikit-learn xgboost shap google-cloud-bigquery db-dtypes jupyterlab
```

For the optional Gemini commentary in step 4, also install:

```bash
python -m pip install google-adk google-genai python-dotenv
```

### 2. Configure Google Cloud access

The scripts and notebooks use BigQuery tables in the project configured in the
source files. Authenticate with Application Default Credentials and make sure
your account can read the source table and write the prepared output table:

```bash
gcloud auth application-default login
```

Alternatively, configure `GOOGLE_APPLICATION_CREDENTIALS` to point to an
authorized service-account credentials file. Do not commit credentials to the
repository.

### 3. Prepare the data

From the repository root, run:

```bash
python 01_prepare_data.py
```

This loads and prepares the data, then writes the result to BigQuery. **The
output table is replaced (truncated) when the script runs.** Verify the
configured project, table, access, and consequences before running it. This
step requires access to the configured BigQuery source table.

### 4. Run the notebooks in order

Start JupyterLab from the repository root:

```bash
jupyter lab
```

Open each notebook and choose **Run All**:

1. `02_explanatory_data_analysis.ipynb` — optional exploration of the prepared
   table.
2. `03_credit_risk_model_development.ipynb` — model comparison and export of
   aggregate results and model artifacts to `model_results/`.
3. `04_customer_test.ipynb` — optional scoring example; requires the artifacts
   from step 2 and BigQuery access.

The customer-test notebook can run without Gemini. To enable the optional
commentary, set `GOOGLE_API_KEY` (or `GEMINI_API_KEY`) in the notebook
environment before starting Jupyter. Use synthetic or appropriately authorized
and de-identified case data only.

## Project contents

| File | Purpose |
| --- | --- |
| `input_load.py` | Loads source or prepared data from BigQuery. |
| `data_processing.py` | Creates the target, selects application-time features, and makes a chronological split. |
| `01_prepare_data.py` | Prepares data and writes the result to BigQuery. |
| `02_explanatory_data_analysis.ipynb` | Explores the prepared data and target. |
| `03_credit_risk_model_development.ipynb` | Compares credit-risk classifiers and exports aggregate results and model artifacts. |
| `04_customer_test.ipynb` | Demonstrates scoring one test case and requesting optional Gemini commentary. |
| `Feature Analysis.xlsx` | Provides a feature dictionary and aggregate source-field summaries. |
| `Citi_Bank_Case_Study.pdf` | Case-study reading material. |
| `model_results/*.csv` | Aggregate model and feature summaries. |

## Requirements and data access

- Python 3.10 or later and the packages imported by the scripts and notebooks.
- Google Cloud authentication and authorized access to the BigQuery project and
  tables configured in the source files.
- A Gemini API key is needed only for the optional Gemini step in
  `04_customer_test.ipynb`.

The repository does not contain the source data. Review the data provider's
terms and your organization's privacy requirements before accessing or
processing any records. The optional Gemini workflow sends selected case
features to the configured Gemini service; use synthetic or appropriately
authorized and de-identified data only.

**Caution:** Running `01_prepare_data.py` writes the prepared dataset to the
configured BigQuery output table using a replace/truncate operation. Verify the
project, table, permissions, and consequences before running it.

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
