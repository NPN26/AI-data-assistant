import streamlit as st

from state import init_session_state
from ui import handle_user_input, render_chat_history, render_sidebar, render_welcome


def main() -> None:
    st.set_page_config(page_title="Ask Your CSV", page_icon="📊", layout="wide")
    st.title("📊 Ask Your CSV")
    st.markdown("Upload data and ask questions in English.")

    init_session_state()
    render_sidebar()

    if st.session_state.df is not None:
        render_chat_history()
        user_input = st.chat_input("Ask a question about your data")
        if user_input:
            handle_user_input(user_input)
    else:
        render_welcome()


main()