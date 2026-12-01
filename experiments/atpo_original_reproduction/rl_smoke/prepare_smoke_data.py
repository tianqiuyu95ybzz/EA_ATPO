from pathlib import Path
import sys

import pyarrow as pa
import pyarrow.parquet as pq


def prepare(source, target):
    if target.exists():
        raise FileExistsError(target)
    dataset = pq.ParquetFile(source)
    table = pa.Table.from_batches([next(dataset.iter_batches(batch_size=2))])
    assert table.num_rows == 2 and "api_key" not in table.column_names
    for row in table.to_pylist():
        assert row["prompt"] == row["extra_info"]["prompt"] and len(row["prompt"]) == 2
        assert row["extra_info"]["atomic_facts"]
        assert all(set(message) == {"role", "content"} for message in row["prompt"])
    # The upstream AgentLoop expects the column. Credentials are loaded from a private file.
    pq.write_table(table.append_column("api_key", pa.array(["", ""], type=pa.string())), target)


if __name__ == "__main__":
    prepare(*(Path(value) for value in sys.argv[1:]))
