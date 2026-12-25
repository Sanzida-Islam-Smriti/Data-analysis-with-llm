"""Run with: python -m tests.test_engine (no API key needed)."""
import json
from backend.data_loader import load_dataset
from llm.engine import ask, execute
from reports.export import pdf_report, word_report

df = load_dataset("data/sample_dataset.csv")
good = 'result = df.groupby("Product_Category")["Total_Sales"].sum().sort_values(ascending=False)'
for bad in ['import os', 'result = df.to_csv("x")', 'result = df.__class__', 'result = df.agg("to_csv")',
            'result = open("x")', 'x = "to_csv"\nresult = df.agg(x)']:
    try:
        execute(bad, df)
    except Exception:
        continue
    raise AssertionError(f"accepted: {bad}")


class Fake:
    replies = [json.dumps({"code": 'result = df["Nope"]'}), json.dumps({"code": good}), "Done. Caption: Sales."]

    def chat(self, messages):
        return self.replies.pop(0)


item = ask(Fake(), "Sales by category?", df, [])
assert len(item["table"]) == 4 and item["query_seconds"] < 0.5
assert pdf_report(item, "m")[:4] == b"%PDF" and word_report(item, "m")[:2] == b"PK"
print("Engine checks passed", round(item["query_seconds"] * 1000, 1), "ms")
