"""Load rows from a BigQuery table."""

from google.cloud import bigquery


def load_table(table_id: str, max_rows: int = 100000):
    """Return a random sample of up to ``max_rows`` rows as a DataFrame.

    The ``ORDER BY RAND()`` query produces an exact-size sample but can be
    expensive for large tables because BigQuery must scan and randomize rows.
    """
    if max_rows < 1:
        raise ValueError("max_rows must be greater than 0")

    client = bigquery.Client(project="project-1c6122b2-e9b4-4f41-bfd")
    table = client.get_table(table_id)
    qualified_table_id = f"{table.project}.{table.dataset_id}.{table.table_id}"
    query = f"SELECT * FROM `{qualified_table_id}` ORDER BY RAND() LIMIT @sample_size"
    job_config = bigquery.QueryJobConfig(
        query_parameters=[
            bigquery.ScalarQueryParameter("sample_size", "INT64", max_rows)
        ]
    )
    return client.query(query, job_config=job_config).to_dataframe(
        create_bqstorage_client=False
    )


def load_final_load(table_id: str):
    """Load the complete, already-preprocessed final table without sampling.

    This function is intended for the output table produced by
    ``data_processing.save_prepared_data``. It does not add random rows,
    does not preserve a row limit, and does not reload the raw source table.
    """
    if not isinstance(table_id, str) or not table_id.strip():
        raise ValueError("table_id must be a non-empty string")

    client = bigquery.Client(project="project-1c6122b2-e9b4-4f41-bfd")
    table = client.get_table(table_id)
    qualified_table_id = f"{table.project}.{table.dataset_id}.{table.table_id}"
    query = f"SELECT * FROM `{qualified_table_id}`"
    return client.query(query).to_dataframe(create_bqstorage_client=False)


if __name__ == "__main__":
    table_id = "project-1c6122b2-e9b4-4f41-bfd.p2p.accepted_2007_to_2018Q4"
    df = load_table(table_id)
    print(df.head())
