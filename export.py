import datetime

import streamlit as st


def export_conversation() -> str | None:
    """Return the conversation as an HTML string, or None if there is nothing to export."""
    if not st.session_state.messages:
        return None

    df = st.session_state.df
    dataset_section = ""
    if df is not None:
        dataset_section = f"""
        <h2>Dataset Information</h2>
        <ul>
            <li>Total Rows: {df.shape[0]}</li>
            <li>Total Columns: {df.shape[1]}</li>
            <li>Column Names: {', '.join(df.columns)}</li>
        </ul>"""

    conversation_html = ""
    for msg in st.session_state.messages:
        if msg["role"] == "user":
            conversation_html += (
                f'<div class="question"><strong>Question:</strong> {msg["content"]}</div>'
            )
        else:
            content = (
                msg["content"]
                .replace("```python", "<pre><code>")
                .replace("```", "</code></pre>")
            )
            conversation_html += (
                f'<div class="answer"><strong>Analysis:</strong><br>{content}</div>'
            )
            if "figure" in msg:
                conversation_html += (
                    "<p><em>[Visualization generated – see application for details]</em></p>"
                )

    return f"""<!DOCTYPE html>
<html>
<head>
    <style>
        body {{ font-family: Arial, sans-serif; margin: 40px; }}
        h1 {{ color: #333; }}
        h2 {{ color: #666; margin-top: 30px; }}
        .question {{ background-color: #f0f0f0; padding: 10px; border-radius: 5px; margin: 10px 0; }}
        .answer {{ padding: 10px; margin: 10px 0; }}
        .metadata {{ color: #999; font-size: 14px; }}
        code {{ background-color: #f5f5f5; padding: 2px 4px; border-radius: 3px; }}
        pre {{ background-color: #f5f5f5; padding: 10px; border-radius: 5px; overflow-x: auto; }}
    </style>
</head>
<body>
    <h1>Data Analysis Report</h1>
    <p class="metadata">Generated on: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M')}</p>
    {dataset_section}
    <h2>Analysis Conversation</h2>
    {conversation_html}
</body>
</html>"""
