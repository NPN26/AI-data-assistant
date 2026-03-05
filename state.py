import pandas as pd
import streamlit as st


def init_session_state() -> None:
    """Initialise all required session-state keys with default values."""
    defaults = {"messages": [], "df": None, "data_summary": None}
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def build_data_summary(df: pd.DataFrame) -> dict:
    """Return a dict of lightweight dataset metadata for use in prompts."""
    return {
        "shape": df.shape,
        "columns": list(df.columns),
        "dtypes": df.dtypes.to_dict(),
        "missing_values": df.isnull().sum().to_dict(),
        "sample": df.head(5).to_string(),
        "stats": df.describe(include="all").to_string(),
    }
