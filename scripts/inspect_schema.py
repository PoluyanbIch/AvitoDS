"""Read Parquet metadata without scanning the event history."""
from pathlib import Path
import json

import duckdb

root = Path(__file__).resolve().parents[1]
con = duckdb.connect()
for path in sorted((root / "public_dataset").glob("*.parquet")):
    parquet = path.as_posix().replace("'", "''")
    schema = con.execute(f"DESCRIBE SELECT * FROM read_parquet('{parquet}')").fetchall()
    metadata = con.execute(
        "SELECT num_rows, num_row_groups FROM parquet_file_metadata(?)", [str(path)]
    ).fetchall()
    print(json.dumps({"file": path.name, "bytes": path.stat().st_size,
                      "schema": schema, "metadata": metadata}), flush=True)
