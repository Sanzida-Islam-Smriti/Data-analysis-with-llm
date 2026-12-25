"""Run with: python -m tests.test_phase3"""
import io
import json

from backend.data_loader import DataLoadError, load_dataset
from backend.schema_inspector import build_schema

df = load_dataset("data/sample_dataset.csv")
schema = build_schema(df)
json.dumps(schema)
assert df.shape == (2000, 15)
assert str(df["Order_Date"].dtype).startswith("datetime")
assert schema["columns"][2]["samples"] == ["<hidden: personal data>"]
other = load_dataset(io.StringIO('[{"a":1,"day":"2024-01-05"}]'), "x.json")
assert build_schema(other)["column_count"] == 2
try:
    load_dataset(io.StringIO(""), "x.txt")
    raise AssertionError("bad extension accepted")
except DataLoadError:
    pass
print("Phase 3 checks passed")
