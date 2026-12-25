"""Describe a dataset as a JSON-ready schema for the UI and the LLM."""
import re

import pandas as pd

PRIVATE_HINTS = re.compile(r"(customer|client|user|person).*name|email|phone|address", re.I)


def column_kind(series: pd.Series) -> str:
    """Classify a column as boolean, numeric, datetime or text."""
    if pd.api.types.is_bool_dtype(series):
        return "boolean"
    if pd.api.types.is_numeric_dtype(series):
        return "numeric"
    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime"
    return "text"


def build_schema(df: pd.DataFrame, descriptions: dict | None = None,
                 hide_private: bool = True, samples: int = 5) -> dict:
    """Return row and column counts plus per-column details."""
    columns = []
    for name in df.columns:
        series = df[name]
        present = series.dropna()
        info = {"name": name, "dtype": str(series.dtype), "kind": column_kind(series),
                "unique": int(present.astype(str).nunique()),
                "nulls": int(series.isna().sum()),
                "description": (descriptions or {}).get(name, "")}
        if hide_private and PRIVATE_HINTS.search(name):
            info["samples"] = ["<hidden: personal data>"]
        else:
            info["samples"] = [str(v) for v in present.unique()[:samples]]
        if info["kind"] in {"numeric", "datetime"} and not present.empty:
            info["min"], info["max"] = str(present.min()), str(present.max())
        columns.append(info)
    return {"rows": len(df), "column_count": df.shape[1], "columns": columns}
