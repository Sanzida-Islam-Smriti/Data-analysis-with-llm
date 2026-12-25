"""Streamlit dashboard: overview, exploration and AI assistant."""
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.ensemble import IsolationForest

from backend.data_loader import DataLoadError, load_dataset
from backend.schema_inspector import build_schema
from llm.engine import ask
from llm.llm_provider import LLMError, LLMProvider
from reports.export import pdf_report, word_report
from visualization.charts import TYPES, auto_type, draw

st.set_page_config(page_title="AI Analytics Platform", page_icon="📊", layout="wide")
st.markdown("<style>[data-testid=stMetric]{border:1px solid #8884;border-left:5px solid #4f6df5;"
            "border-radius:10px;padding:12px}h1{color:#4f6df5}</style>", unsafe_allow_html=True)
st.title("AI-Powered Data Analytics Platform")
state = st.session_state

upload = st.sidebar.file_uploader("Upload CSV or JSON", type=["csv", "json"])
try:
    raw = load_dataset(upload) if upload else load_dataset("data/sample_dataset.csv")
except (DataLoadError, FileNotFoundError) as error:
    st.error(str(error))
    st.stop()
name = upload.name if upload else "sample_dataset.csv"
if state.get("name") != name:
    state.name, state.history = name, []

df = raw.copy()
if st.sidebar.checkbox("Remove duplicate rows"):
    df = df.drop_duplicates()
if st.sidebar.checkbox("Fill missing values"):
    for c in df.columns[df.isna().any()]:
        if pd.api.types.is_numeric_dtype(df[c]):
            df[c] = df[c].fillna(df[c].median())
        elif not pd.api.types.is_datetime64_any_dtype(df[c]):
            df[c] = df[c].fillna("Unknown")

st.sidebar.header("Global filters")
filters = []
for c in df.columns:
    if pd.api.types.is_datetime64_any_dtype(df[c]) and df[c].notna().any():
        span = st.sidebar.date_input(c, (df[c].min().date(), df[c].max().date()), key=f"{name}{c}")
        if len(span) == 2 and span != (df[c].min().date(), df[c].max().date()):
            df = df[df[c].dt.date.between(*span)]
            filters.append(f"{c}: {span[0]} to {span[1]}")
    elif not pd.api.types.is_numeric_dtype(df[c]) and 1 < df[c].nunique() <= 30:
        chosen = st.sidebar.multiselect(c, sorted(df[c].dropna().astype(str).unique()), key=f"{name}{c}")
        if chosen:
            df = df[df[c].astype(str).isin(chosen)]
            filters.append(f"{c}: {', '.join(chosen)}")
if df.empty:
    st.warning("No rows match the filters.")
    st.stop()

nums = list(df.select_dtypes("number").columns)
cats = [c for c in df.columns if 1 < df[c].nunique() <= 30 and c not in nums]
dates = list(df.select_dtypes("datetime").columns)
overview, explore, assistant = st.tabs(["Overview", "Data Exploration", "AI Assistant"])

with overview:
    for col, (label, value) in zip(st.columns(4), [("Records", len(df)), ("Columns", df.shape[1]),
            ("Missing values", int(df.isna().sum().sum())), ("Duplicates", int(df.duplicated().sum()))]):
        col.metric(label, f"{value:,}")
    st.subheader("Data quality")
    quality = pd.DataFrame({"missing %": df.isna().mean() * 100, "unique": df.nunique()})
    if nums:
        q1, q3 = df[nums].quantile(.25), df[nums].quantile(.75)
        spread = 1.5 * (q3 - q1)
        quality["IQR outliers"] = ((df[nums] < q1 - spread) | (df[nums] > q3 + spread)).sum()
        st.dataframe(df[nums].describe().T)
    st.dataframe(quality)
    if nums:
        measure = st.selectbox("Measure", nums, index=max(0, len(nums) - 1))
        if dates:
            month = df.assign(Month=df[dates[0]].dt.to_period("M").astype(str))
            st.plotly_chart(px.line(month.groupby("Month", as_index=False)[measure].sum(), x="Month", y=measure, title=f"Monthly {measure}"))
            if cats:
                anim = month.assign(Year=month[dates[0]].dt.year).groupby(["Year", cats[0]], as_index=False)[measure].sum()
                st.plotly_chart(px.bar(anim.sort_values("Year"), x=cats[0], y=measure, color=cats[0], animation_frame="Year",
                                       range_y=[min(0, anim[measure].min()), anim[measure].max() * 1.1], title=f"{measure} by year"))
        if len(cats) > 1:
            pair = st.multiselect("Compare by two groups", cats, cats[:2], max_selections=2)
            if len(pair) == 2:
                grouped = df.groupby(pair, as_index=False)[measure].sum()
                st.plotly_chart(px.bar(grouped, x=pair[0], y=measure, color=pair[1], barmode="group", title=f"{measure} by group"))
                if (grouped[measure] > 0).all():
                    st.plotly_chart(px.sunburst(grouped, path=pair, values=measure, title=f"{measure} breakdown"))
        country = next((c for c in df.columns if "country" in c.lower()), None)
        if country:
            geo = df.groupby(country, as_index=False)[measure].sum()
            st.plotly_chart(px.choropleth(geo, locations=country, locationmode="country names", color=measure, title=f"{measure} by country"))
        if len(nums) > 1:
            st.plotly_chart(px.imshow(df[nums].corr(), text_auto=".2f", title="Correlation heatmap"))
        st.plotly_chart(px.histogram(df, x=measure, marginal="box", title=f"Distribution of {measure}"))

with explore:
    shown = st.multiselect("Columns", list(df.columns), list(df.columns))
    view = df
    if nums:
        pick = st.selectbox("Numeric filter", nums)
        low, high = float(df[pick].min()), float(df[pick].max())
        if low < high:
            lo, hi = st.slider("Range", low, high, (low, high))
            view = df[df[pick].between(lo, hi)]
    st.dataframe(view[shown])
    st.download_button("Download filtered CSV", view[shown].to_csv(index=False), "filtered.csv")

    if len(nums) > 1:
        st.subheader("Anomaly detection (Isolation Forest)")
        share = st.slider("Expected share of anomalies", 0.01, 0.10, 0.02)
        values = df[nums].fillna(df[nums].median())
        odd = df[IsolationForest(contamination=share, random_state=42).fit_predict(values) == -1]
        st.write(f"{len(odd)} unusual rows")
        st.dataframe(odd)
        st.plotly_chart(px.scatter(df.assign(anomaly=df.index.isin(odd.index)), x=nums[0], y=nums[-1], color="anomaly", title="Anomalies"))
    if cats and nums:
        st.subheader("Comparative analysis")
        group = st.selectbox("Compare within", cats)
        sides = st.multiselect("Two values", sorted(df[group].dropna().astype(str).unique()), max_selections=2)
        if len(sides) == 2:
            part = df[df[group].astype(str).isin(sides)]
            table = part.groupby(group)[nums].agg("mean").T
            st.dataframe(table)
            target = st.selectbox("Chart measure", nums, key="cmp")
            st.plotly_chart(px.box(part, x=group, y=target, title=f"{target}: {sides[0]} vs {sides[1]}"))

with assistant:
    synonyms = st.text_input("Synonyms (optional)", placeholder="revenue = Total_Sales")
    preset = None
    for col, (label, text) in zip(st.columns(3), [
            ("Dataset overview", "Summarise the main numeric columns"),
            ("Trends", "Show the monthly trend of the main sales or value column"),
            ("Anomalies", "Show the 10 rows with the most extreme values of the main value column")]):
        if col.button(label):
            preset = text
    if st.button("Clear conversation"):
        state.history = []
    question = st.chat_input("Ask about your data") or preset
    if question:
        try:
            with st.spinner("Analyzing..."):
                state.history = (state.history + [ask(LLMProvider(), question[:500], df, state.history, synonyms)])[-5:]
        except (LLMError, ValueError) as error:
            st.error("The question failed.")
            st.code(str(error), language=None)
    for i, item in enumerate(state.history):
        st.chat_message("user").write(item["question"])
        with st.chat_message("assistant"):
            st.markdown(item["answer"])
            st.dataframe(item["table"])
            with st.expander("Executed code"):
                st.code(item["code"])
            st.caption(f"Query {item['query_seconds'] * 1000:.0f} ms · total {item['total_seconds']:.1f} s")
            kind = st.selectbox("Chart type", TYPES, TYPES.index(auto_type(item["table"])), key=f"k{i}{item['question']}")
            try:
                fig = draw(item["table"], kind, item["question"])
            except ValueError:
                fig = None
                st.info("That chart type does not suit this result.")
            png = None
            if fig:
                st.plotly_chart(fig, key=f"f{i}")
                st.caption(item["caption"])
            if st.checkbox("Prepare downloads", key=f"d{i}{item['question']}"):
                if fig:
                    try:
                        png, svg = fig.to_image("png"), fig.to_image("svg")
                        st.download_button("PNG", png, "chart.png", key=f"p{i}")
                        st.download_button("SVG", svg, "chart.svg", key=f"s{i}")
                    except Exception:
                        st.warning("Image export needs Chrome. Run: plotly_get_chrome")
                meta = f"Dataset: {name}. Filters at export: {'; '.join(filters) or 'none'}"
                st.download_button("PDF report", pdf_report(item, meta, png), "report.pdf", key=f"r{i}")
                st.download_button("Word report", word_report(item, meta, png), "report.docx", key=f"w{i}")