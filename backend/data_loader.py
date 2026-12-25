"""Load CSV or JSON files into a validated Pandas DataFrame."""
from pathlib import Path
from typing import IO

import pandas as pd

MAX_BYTES = 50 * 1024 * 1024


class DataLoadError(Exception):
    """A readable error raised when a file cannot be loaded."""


def load_dataset(source: str | Path | IO, filename: str = "") -> pd.DataFrame:
    """Read a path or uploaded file object. The extension picks the reader."""
    name = filename or getattr(source, "name", str(source))
    suffix = Path(name).suffix.lower()
    if suffix not in {".csv", ".json"}:
        raise DataLoadError("Only CSV and JSON files are supported.")
    if getattr(source, "size", 0) > MAX_BYTES:
        raise DataLoadError("The file is larger than 50 MB.")
    try:
        df = pd.read_csv(source) if suffix == ".csv" else pd.read_json(source)
    except (ValueError, OSError) as exc:
        raise DataLoadError(f"Could not read the file: {exc}") from exc
    if df.empty:
        raise DataLoadError("The file has no data rows.")
    df.columns = [str(c).strip() for c in df.columns]
    if df.columns.duplicated().any():
        raise DataLoadError("Column names must be unique.")
    return parse_dates(df)


def parse_dates(df: pd.DataFrame) -> pd.DataFrame:
    """Convert text columns to datetime when at least 90% of values parse."""
    for column in df.select_dtypes(include=["object", "string"]).columns:
        values = df[column].dropna().astype(str)
        if values.empty or not values.head(50).str.match(r"^\d{4}-\d{1,2}-\d{1,2}|^\d{1,2}/\d{1,2}/\d{4}").all():
            continue
        parsed = pd.to_datetime(df[column], errors="coerce", format="mixed")
        if parsed.notna().sum() >= 0.9 * len(values):
            df[column] = parsed
    return df
