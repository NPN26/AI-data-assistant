import pandas as pd
import streamlit as st
from groq import Groq

from config import (
    HISTORY_TRUNCATE_LEN,
    HISTORY_WINDOW,
    LARGE_DF_THRESHOLD,
)


@st.cache_resource
def get_client() -> Groq:
    """Return a cached Groq client."""
    return Groq(api_key=st.secrets["GROQ_API_KEY"])


def build_data_context(df: pd.DataFrame, summary: dict) -> str:
    """Return a compact text description of *df* suitable for the system prompt."""
    if len(df) > LARGE_DF_THRESHOLD:
        return (
            f"Dataset shape: {summary['shape']}\n"
            f"Columns: {', '.join(summary['columns'])}\n"
            f"Data types: {summary['dtypes']}\n"
            f"Sample rows:\n{summary['sample']}\n"
            f"Basic statistics:\n{summary['stats']}"
        )
    return f"Full dataset:\n{df.to_string()}"


def build_system_prompt(data_context: str) -> str:
    return f"""You are a helpful data analyst assistant.

The user has uploaded a CSV file with the following information:
{data_context}

The data is loaded in a pandas DataFrame called `df`.

Guidelines:
- Answer the user's question clearly and concisely.
- If the question requires analysis, write Python code using pandas, matplotlib, or seaborn.
- For visualizations, always use plt.figure() before plotting and include plt.tight_layout().
- Always validate data before operations (check for nulls, data types, etc.).
- If you can't answer due to data limitations, explain why.
- Summarize findings, insights, and any relevant statistics or visual trends.
- If a chart would help, generate it with matplotlib or seaborn.

When writing code:
- Imports are already available: pandas as pd, matplotlib.pyplot as plt, seaborn as sns.
- The dataframe is available as `df`.
- Use plt.figure(figsize=(10, 6)) for better display.
- Always add titles and labels to plots.
"""


def build_messages(system_prompt: str, history: list, user_input: str) -> list:
    """Build the message list to send to the LLM, including a rolling history window."""
    messages = [{"role": "system", "content": system_prompt}]
    for msg in history[-HISTORY_WINDOW:]:
        content = msg["content"]
        if len(content) > HISTORY_TRUNCATE_LEN:
            content = content[:HISTORY_TRUNCATE_LEN] + "..."
        messages.append({"role": msg["role"], "content": content})
    messages.append({"role": "user", "content": user_input})
    return messages
