import datetime

import pandas as pd
import streamlit as st

from code_runner import handle_code_blocks
from config import MAX_COMPLETION_TOKENS, MAX_TOKENS, MODEL_NAME, TEMPERATURE
from export import export_conversation
from llm import build_data_context, build_messages, build_system_prompt, get_client
from security import sanitize_dataframe_for_prompt, validate_llm_output, validate_user_input
from state import build_data_summary


def render_sidebar() -> None:
    with st.sidebar:
        st.header("Data Upload")
        uploaded_file = st.file_uploader("Upload a CSV/JSON/Excel file", type=["csv", "json", "xlsx"])

        if uploaded_file:
            try:
                if uploaded_file.type == "application/json":
                    df = pd.read_json(uploaded_file)
                elif uploaded_file.type == "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet":
                    df = pd.read_excel(uploaded_file)
                else:
                    df = pd.read_csv(uploaded_file)
                st.session_state.df = df
                st.session_state.data_summary = build_data_summary(df)
                st.success(
                    f"File uploaded successfully! "
                    f"Loaded {df.shape[0]} rows and {df.shape[1]} columns."
                )

                safe_df = sanitize_dataframe_for_prompt(df)
                flagged_cols = [
                    orig for orig, safe in zip(df.columns, safe_df.columns)
                    if str(orig) != str(safe)
                ]
                if flagged_cols:
                    st.warning(
                        f"⚠️ Suspicious content detected in column name(s): "
                        f"{flagged_cols}.  These have been sanitized in the "
                        f"prompt to prevent indirect prompt injection."
                    )
                with st.expander("Preview Data"):
                    col1, col2 = st.columns(2)
                    with col1:
                        st.metric("Rows", df.shape[0])
                        st.metric("Columns", df.shape[1])
                    with col2:
                        st.metric(
                            "Memory Usage",
                            f"{df.memory_usage(deep=True).sum() / 1024 ** 2:.2f} MB",
                        )
                        st.metric("Missing Values", int(df.isnull().sum().sum()))
            except Exception as exc:
                st.error(f"Error reading CSV file: {exc}")
        else:
            st.info("Please upload a CSV/JSON/Excel file to get started.")

        if st.session_state.messages:
            st.markdown("---")
            st.header("Export Options")
            if st.button("Generate Report"):
                export_html = export_conversation()
                st.download_button(
                    label="📥 Download Report (HTML)",
                    data=export_html,
                    file_name=(
                        f"data_analysis_"
                        f"{datetime.datetime.now().strftime('%Y%m%d_%H%M')}.html"
                    ),
                    mime="text/html",
                )
                st.info("💡 Tip: Open the HTML file and print to PDF for best results.")


def render_chat_history() -> None:
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if "figure" in msg:
                st.pyplot(msg["figure"])


def handle_user_input(user_input: str) -> None:
    check = validate_user_input(user_input)
    if not check.is_safe:
        with st.chat_message("assistant"):
            st.warning(
                f"⚠️ **Input blocked:** {check.reason}\n\n"
                "This is a safety measure to prevent prompt injection attacks. "
                "Please rephrase your question."
            )
        return

    df = st.session_state.df
    st.session_state.messages.append({"role": "user", "content": user_input})

    with st.chat_message("user"):
        st.markdown(user_input)

    data_context = build_data_context(df, st.session_state.data_summary)
    system_prompt = build_system_prompt(data_context)
    messages = build_messages(system_prompt, st.session_state.messages, user_input)

    with st.chat_message("assistant"):
        placeholder = st.empty()
        with st.spinner("Analyzing your data..."):
            try:
                response = get_client().chat.completions.create(
                    model=MODEL_NAME,
                    messages=messages,
                    temperature=TEMPERATURE,
                    max_tokens=MAX_TOKENS,
                    max_completion_tokens=MAX_COMPLETION_TOKENS,
                )
                reply = response.choices[0].message.content
                st.caption(f"Model used: `{response.model}`")

                output_check = validate_llm_output(reply)
                if not output_check.is_safe:
                    st.warning(
                        "⚠️ The model's response may have been influenced by a "
                        "prompt injection attempt.  Review the answer carefully."
                    )

                placeholder.markdown(reply)

                fig = handle_code_blocks(reply, df) if "```python" in reply else None

                record = {"role": "assistant", "content": reply}
                if fig:
                    record["figure"] = fig
                st.session_state.messages.append(record)

            except Exception as exc:
                st.error(f"Error generating response: {exc}")
                st.info("Please try again or rephrase your question.")


def render_welcome() -> None:
    _, col, _ = st.columns([1, 1, 1])
    with col:
        st.info("Please upload a CSV file to get started.")
        st.markdown("### 💡 Example questions you can ask:")
        st.markdown(
            "- What are the main trends in my data?\n"
            "- Show me a correlation matrix\n"
            "- Create a bar chart of the top 10 categories\n"
            "- What's the average value by month?\n"
            "- Are there any outliers in the price column?"
        )
