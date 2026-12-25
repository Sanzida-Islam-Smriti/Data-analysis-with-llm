# AI-Powered Data Analytics & Visualization Platform

## Setup (use Python 3.12)
    python -m venv .venv
    .venv\Scripts\activate          # Windows
    source .venv/bin/activate       # macOS/Linux
    pip install -r requirements.txt

Copy `.env.example` to `.env`, add your Groq API key, then run:

    python test_connection.py

Note: AI questions send dataset schema, sample values and results to the LLM provider.

    streamlit run app.py
