"""Question -> Pandas code -> safe execution -> explanation."""
import ast, json, re, time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as Timeout
import pandas as pd
from backend.schema_inspector import PRIVATE_HINTS, build_schema

METHODS = set("""groupby agg aggregate sum mean median min max count size nunique std var quantile sort_values sort_index
head tail nlargest nsmallest reset_index set_index value_counts unique idxmax idxmin round abs rename to_frame isin between
contains lower upper strip startswith str dt year month quarter day day_name month_name to_period astype to_timestamp resample
pivot_table unstack stack loc iloc fillna dropna notna isna drop_duplicates merge corr describe pct_change diff cumsum rank
div mul add sub assign transform columns index shape values first last concat to_datetime Grouper NamedAgg cut""".split())
AGGS = set("sum mean median min max count size nunique std var first last".split())
NODES = (ast.Module, ast.Assign, ast.Expr, ast.Name, ast.Attribute, ast.Call, ast.Constant, ast.Subscript, ast.Slice,
         ast.List, ast.Tuple, ast.Dict, ast.BinOp, ast.UnaryOp, ast.Compare, ast.BoolOp, ast.keyword, ast.Load, ast.Store,
         ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.BitAnd, ast.BitOr, ast.Invert, ast.USub,
         ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.And, ast.Or, ast.Not)


class UnsafeCode(ValueError):
    """Generated code used something outside the allowlist."""


def validate(code: str, columns) -> None:
    tree = ast.parse(code)
    if len(code) > 2000:
        raise UnsafeCode("Code is too long.")
    names = {"df", "pd"} | {t.id for n in ast.walk(tree) if isinstance(n, ast.Assign)
                            for t in n.targets if isinstance(t, ast.Name)}
    for node in ast.walk(tree):
        if not isinstance(node, NODES):
            raise UnsafeCode(f"Not allowed: {type(node).__name__}")
        if isinstance(node, ast.Name) and node.id not in names:
            raise UnsafeCode(f"Unknown name: {node.id}")
        if isinstance(node, ast.Attribute) and (node.attr not in METHODS or isinstance(node.ctx, ast.Store)):
            raise UnsafeCode(f"Method not allowed: {node.attr}")
        if isinstance(node, ast.Assign) and not all(isinstance(t, ast.Name) and t.id not in {"df", "pd"} for t in node.targets):
            raise UnsafeCode("Only new variables can be assigned.")
        if isinstance(node, ast.keyword) and node.arg is None:
            raise UnsafeCode("** is not allowed.")
        if isinstance(node, ast.Call):
            # Pandas runs method names passed as strings, so check them too.
            agg = isinstance(node.func, ast.Attribute) and node.func.attr in {"agg", "aggregate", "transform"}
            parts = node.args + [k.value for k in node.keywords] if agg else [k.value for k in node.keywords if k.arg == "aggfunc"]
            for part in parts:
                for sub in ast.walk(part):
                    if isinstance(sub, ast.Name):
                        raise UnsafeCode("Aggregations must be written literally.")
                    if isinstance(sub, ast.Constant) and isinstance(sub.value, str) and sub.value not in AGGS | set(columns):
                        raise UnsafeCode(f"Aggregation not allowed: {sub.value}")


def execute(code: str, df: pd.DataFrame, timeout: float = 5.0):
    """Validate and run code. It must assign `result`. Returns (result, seconds)."""
    validate(code, df.columns)
    scope = {"__builtins__": {}, "df": df.copy(), "pd": pd}
    pool = ThreadPoolExecutor(max_workers=1)
    start = time.perf_counter()
    try:
        pool.submit(exec, compile(code, "<llm>", "exec"), scope).result(timeout)
    except Timeout:
        raise TimeoutError("The query took too long.")
    finally:
        pool.shutdown(wait=False)
    result = scope.get("result")
    if result is None or (hasattr(result, "empty") and result.empty):
        raise ValueError("No `result` variable was assigned." if result is None else
                         "The result is empty. Check filter values, spelling and date range.")
    return result, time.perf_counter() - start


def to_table(result) -> pd.DataFrame:
    if isinstance(result, pd.DataFrame):
        return result.reset_index() if not isinstance(result.index, pd.RangeIndex) else result
    if isinstance(result, pd.Series):
        return result.rename(result.name or "value").reset_index()
    return pd.DataFrame({"value": result if pd.api.types.is_list_like(result) else [result]})


def ask(llm, question: str, df: pd.DataFrame, history: list, synonyms: str = "") -> dict:
    """Run the three phases, allowing one automatic correction."""
    start = time.perf_counter()
    past = json.dumps([{k: h[k] for k in ("question", "code", "answer")} for h in history[-5:]])[-5000:]
    system = ("Write Pandas code on DataFrame df. Reply only JSON: {\"code\": \"...\", \"intent\": \"...\"}. Store the answer in "
              "`result`. Use df[\"column\"] syntax. No imports, lambdas, loops, f-strings or **. Monthly: "
              "df.groupby(df[\"date\"].dt.to_period(\"M\").astype(\"str\"))[...]. Allowed methods: " + " ".join(sorted(METHODS)))
    user = (f"Schema: {json.dumps(build_schema(df, samples=3))}\nSynonyms: {synonyms}\n"
            f"Previous turns: {past}\nQuestion: {question}")
    values = {c: sorted(df[c].dropna().astype(str).unique()) for c in df.columns
              if not PRIVATE_HINTS.search(c) and not pd.api.types.is_numeric_dtype(df[c]) and df[c].nunique() <= 50}
    system += " The last line must assign `result`. Filter only with exact values listed. Do not filter unless asked."
    user = f"Exact column values: {json.dumps(values)}\n" + user
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    for attempt in range(2):
        reply = llm.chat(messages)
        try:
            plan = json.loads(re.search(r"\{.*\}", reply, re.S).group())
            result, seconds = execute(plan["code"], df)
            break
        except Exception as error:
            if attempt:
                raise ValueError(f"I could not answer that: {error}\n\nModel reply:\n{reply[:800]}") from error
            messages += [{"role": "assistant", "content": reply},
                         {"role": "user", "content": f"That failed: {error}. Return corrected JSON."}]
    table = to_table(result)
    shared = table.drop(columns=[c for c in table.columns if PRIVATE_HINTS.search(str(c))])
    answer = llm.chat([{"role": "user", "content":
        "Answer in short Markdown using only these results. State key numbers; no unsupported causes. "
        "Finish with a line starting 'Caption:' describing a chart of them.\n"
        f"Question: {question}\nResult (first 30 of {len(table)} rows):\n{shared.head(30).to_csv(index=False)}"}])
    answer, _, caption = answer.partition("Caption:")
    return {"question": question, "code": plan["code"], "answer": answer.strip(), "caption": caption.strip(" *\n"),
            "table": table, "query_seconds": seconds, "total_seconds": time.perf_counter() - start}
