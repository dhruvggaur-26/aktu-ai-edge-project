"""
SentiEdge AI — Sentiment Analytics & Perception Modeling View
"""

import pandas as pd
import altair as alt
import streamlit as st
from src.knowledge.db import KnowledgeBaseDB
from src.dashboard.theme import (
    BG_PANEL, BG_ELEVATED, BORDER_SUBTLE, TEXT_MAIN, TEXT_MUTED,
    ACCENT_PRIMARY, ACCENT_CYAN, STATUS_SUCCESS, STATUS_WARNING, STATUS_DANGER,
    get_svg_icon, render_html_recent_table
)


def render_sentiment_view(db: KnowledgeBaseDB):
    """Render the Sentiment Analytics interface with Cardiff XLM-RoBERTa distributions."""
    st.markdown(
        f"""
        <div style="margin-bottom: 20px;">
            <div style="font-size: 1.4rem; font-weight: 700; color: {TEXT_MAIN}; letter-spacing: -0.02em;">
                Sentiment & Tone Analytics
            </div>
            <div style="font-size: 0.85rem; color: {TEXT_MUTED}; margin-top: 4px;">
                Cross-lingual administrative sentiment classification computed by <code>cardiffnlp/twitter-xlm-roberta-base-sentiment</code>. Scores represent model softmax confidence across positive, neutral, and negative polarities.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with db.get_connection() as conn:
        cursor = conn.cursor()

        # Overall sentiment counts
        cursor.execute("SELECT sentiment, COUNT(*), ROUND(AVG(sentiment_confidence), 4) FROM documents GROUP BY sentiment")
        sent_stats = {r[0]: (r[1], r[2]) for r in cursor.fetchall()}

        # Sentiment by language
        cursor.execute("SELECT language, sentiment, COUNT(*) FROM documents GROUP BY language, sentiment")
        lang_sent = cursor.fetchall()

        # Sentiment by source portal
        cursor.execute("""
            SELECT source, sentiment, COUNT(*) 
            FROM documents 
            WHERE source IS NOT NULL AND source != ''
            GROUP BY source, sentiment
            ORDER BY source
        """)
        source_sent = cursor.fetchall()

    pos_cnt, pos_conf = sent_stats.get("positive", (0, 0.0))
    neu_cnt, neu_conf = sent_stats.get("neutral", (0, 0.0))
    neg_cnt, neg_conf = sent_stats.get("negative", (0, 0.0))
    total = pos_cnt + neu_cnt + neg_cnt

    # Metric Cards
    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Neutral Tone", f"{neu_cnt:,}", f"{(neu_cnt/total*100) if total else 0:.1f}% of corpus · Avg Conf: {neu_conf*100:.1f}%")
    s2.metric("Positive Tone", f"{pos_cnt:,}", f"{(pos_cnt/total*100) if total else 0:.1f}% of corpus · Avg Conf: {pos_conf*100:.1f}%")
    s3.metric("Negative Tone", f"{neg_cnt:,}", f"{(neg_cnt/total*100) if total else 0:.1f}% of corpus · Avg Conf: {neg_conf*100:.1f}%")
    s4.metric("Active Model", "Cardiff XLM-R", "3-Class Softmax")

    st.markdown("<div style='margin-top: 24px;'></div>", unsafe_allow_html=True)

    # Chart 1: Sentiment by Language
    c_col1, c_col2 = st.columns(2)

    with c_col1:
        st.markdown(
            f"""
            <div class="panel-header">
                <span class="panel-title">Sentiment Distribution by Language</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        data_ls = []
        for r in lang_sent:
            data_ls.append({
                "Language": "English" if r[0] == "en" else ("Hindi" if r[0] == "hi" else "Marathi"),
                "Sentiment": r[1].capitalize(),
                "Documents": r[2],
            })
        df_ls = pd.DataFrame(data_ls)
        chart_ls = alt.Chart(df_ls).mark_bar().encode(
            x=alt.X("Documents:Q", title="Document Volume"),
            y=alt.Y("Language:N", title=None),
            color=alt.Color("Sentiment:N", scale=alt.Scale(
                domain=["Positive", "Neutral", "Negative"],
                range=[STATUS_SUCCESS, TEXT_MUTED, STATUS_DANGER]
            )),
            tooltip=["Language", "Sentiment", "Documents"]
        ).properties(height=240).configure_view(strokeWidth=0).configure_axis(
            labelColor=TEXT_MUTED, titleColor=TEXT_MUTED, gridColor=BORDER_SUBTLE
        )
        st.altair_chart(chart_ls, use_container_width=True)

    with c_col2:
        st.markdown(
            f"""
            <div class="panel-header">
                <span class="panel-title">Sentiment Distribution by Source Portal</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        data_src = []
        for r in source_sent:
            data_src.append({
                "Source": r[0][:22],
                "Sentiment": r[1].capitalize(),
                "Documents": r[2],
            })
        df_src = pd.DataFrame(data_src)
        chart_src = alt.Chart(df_src).mark_bar().encode(
            x=alt.X("Documents:Q", title="Document Volume"),
            y=alt.Y("Source:N", sort="-x", title=None),
            color=alt.Color("Sentiment:N", scale=alt.Scale(
                domain=["Positive", "Neutral", "Negative"],
                range=[STATUS_SUCCESS, TEXT_MUTED, STATUS_DANGER]
            )),
            tooltip=["Source", "Sentiment", "Documents"]
        ).properties(height=240).configure_view(strokeWidth=0).configure_axis(
            labelColor=TEXT_MUTED, titleColor=TEXT_MUTED, gridColor=BORDER_SUBTLE
        )
        st.altair_chart(chart_src, use_container_width=True)

    st.markdown("<div style='margin-top: 24px;'></div>", unsafe_allow_html=True)

    # Document-Level Sentiment Inspector
    st.markdown(
        f"""
        <div class="panel-header">
            <span class="panel-title">Document-Level Sentiment Ledger</span>
            <span class="meta-pill">Filter by Polarity</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    sent_choice = st.radio("Display Polarity", ["All", "positive", "neutral", "negative"], horizontal=True)
    with db.get_connection() as conn:
        cursor = conn.cursor()
        w_sql = "WHERE sentiment = ?" if sent_choice != "All" else ""
        p_sql = [sent_choice] if sent_choice != "All" else []
        cursor.execute(f"""
            SELECT id, title, source, language, sentiment, sentiment_confidence, date_collected
            FROM documents
            {w_sql}
            ORDER BY sentiment_confidence DESC
            LIMIT 30
        """, p_sql)
        doc_rows = cursor.fetchall()

    if doc_rows:
        st.markdown(render_html_recent_table(doc_rows), unsafe_allow_html=True)
    else:
        st.info("No records matching the selected polarity.")
