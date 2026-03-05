import warnings

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st


def _code_error_hint(error: Exception) -> str:
    err = str(error)
    if "NameError" in err:
        return "This might mean a column name is misspelled or doesn't exist."
    if "TypeError" in err:
        return "This often happens when trying to plot non-numeric data."
    if "KeyError" in err:
        return "The specified column might not exist in your dataset."
    return "Try rephrasing your question or check your data format."


def execute_code_block(code: str, df: pd.DataFrame) -> plt.Figure | None:
    """Execute a single Python code block and return a Figure if one was created."""
    with warnings.catch_warnings(record=True) as captured_warnings:
        warnings.simplefilter("always")
        plt.figure(figsize=(10, 6))
        exec_globals = {"df": df, "pd": pd, "plt": plt, "sns": sns, "st": st}
        exec(code.strip(), exec_globals)  # noqa: S102

        for w in captured_warnings:
            st.info(f"Note: {w.message}")

        fig = plt.gcf()
        if fig.get_axes():
            return fig
        plt.close()
        return None


def handle_code_blocks(reply: str, df: pd.DataFrame) -> plt.Figure | None:
    """Extract and run every Python code block in *reply*; return the last Figure produced."""
    last_fig = None
    for raw_block in reply.split("```python")[1:]:
        code = raw_block.split("```")[0]
        try:
            fig = execute_code_block(code, df)
            if fig:
                st.pyplot(fig)
                last_fig = fig
        except Exception as exc:
            st.error(f"Code execution failed: {type(exc).__name__}")
            st.info(_code_error_hint(exc))
            st.code(code, language="python")
    return last_fig
