"""Chart selection and drawing."""
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

TYPES = ["table", "bar", "line", "scatter", "histogram", "box"]


def auto_type(t) -> str:
    nums = t.select_dtypes("number").columns
    if len(t) < 2 or not len(nums) or t.shape[1] > 4:
        return "table"
    if t.shape[1] == 1:
        return "histogram"
    first = str(t.columns[0]).lower()
    if t.dtypes.iloc[0].kind == "M" or any(w in first for w in ("date", "month", "year", "quarter")):
        return "line"
    if t.shape[1] == 2 and len(nums) == 2:
        return "scatter"
    return "bar" if len(t) <= 50 else "table"


def draw(t, kind: str, title: str):
    """Return a Plotly figure, or None when the data does not suit one."""
    nums = list(t.select_dtypes("number").columns)
    if kind == "table" or not nums:
        return None
    x, y = t.columns[0], nums[-1]
    if kind == "histogram":
        return px.histogram(t, x=y, title=title)
    if kind == "scatter":
        fig = px.scatter(t, x=x, y=y, title=title)
        d = t[[x, y]].dropna()
        if x in nums and d[x].nunique() > 1:
            m, c = np.polyfit(d[x], d[y], 1)
            xs = np.array([d[x].min(), d[x].max()])
            fig.add_trace(go.Scatter(x=xs, y=m * xs + c, name="Regression line"))
        return fig
    return {"bar": px.bar, "line": px.line, "box": px.box}[kind](t, x=x, y=y, title=title)
