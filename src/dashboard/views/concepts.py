"""
SentiEdge AI — Concept Discovery & Policy Taxonomy Explorer View
"""

import pandas as pd
import altair as alt
import streamlit as st
from src.knowledge.db import KnowledgeBaseDB
from src.dashboard.theme import (
    BG_PANEL, BG_ELEVATED, BORDER_SUBTLE, TEXT_MAIN, TEXT_MUTED,
    ACCENT_PRIMARY, ACCENT_CYAN, STATUS_SUCCESS, get_svg_icon, render_html_concept_table
)


def render_concepts_view(db: KnowledgeBaseDB):
    """Render the Concept Explorer showcasing Multilingual E5 concept taxonomy."""
    st.markdown(
        f"""
        <div style="margin-bottom: 20px;">
            <div style="font-size: 1.4rem; font-weight: 700; color: {TEXT_MAIN}; letter-spacing: -0.02em;">
                Concept Explorer & Policy Taxonomy
            </div>
            <div style="font-size: 0.85rem; color: {TEXT_MUTED}; margin-top: 4px;">
                Unsupervised semantic concept mapping powered by <code>intfloat/multilingual-e5-base</code>. Scores represent vector cosine similarity to policy taxonomy definitions.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Filter Controls
    c_f1, c_f2 = st.columns([2, 1])
    with c_f1:
        search_kw = st.text_input("Filter Concepts by Keyword", placeholder="e.g. Agriculture, Energy, Tribal, Security...")
    with c_f2:
        lang_filter = st.selectbox("Document Language", ["All Languages", "en (English)", "hi (Hindi)", "mr (Marathi)"])

    lang_where = ""
    params = []
    if lang_filter != "All Languages":
        lang_code = lang_filter.split()[0]
        lang_where = "AND d.language = ?"
        params.append(lang_code)

    with db.get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute(f"""
            SELECT c.concept_name, COUNT(c.id) as doc_count, ROUND(AVG(c.score), 4) as avg_score
            FROM concepts c
            JOIN documents d ON c.doc_id = d.id
            WHERE 1=1 {lang_where}
            GROUP BY c.concept_name
            ORDER BY doc_count DESC
        """, params)
        all_concepts = cursor.fetchall()

    if search_kw.strip():
        all_concepts = [c for c in all_concepts if search_kw.strip().lower() in c[0].lower()]

    if not all_concepts:
        st.info("No concepts matching query.")
        return

    # Visual Concept Distribution Row
    c_col_chart, c_col_tbl = st.columns([1, 1.2])

    with c_col_chart:
        st.markdown(
            f"""
            <div class="panel-header">
                <span class="panel-title">E5 Semantic Similarity Distribution</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        df_concepts = pd.DataFrame(all_concepts, columns=["Concept", "Document Count", "Avg E5 Similarity"])
        chart = alt.Chart(df_concepts.head(12)).mark_bar(cornerRadius=4).encode(
            x=alt.X("Document Count:Q", title="Document Volume"),
            y=alt.Y("Concept:N", sort="-x", title=None),
            color=alt.Color("Avg E5 Similarity:Q", scale=alt.Scale(scheme="blues"), title="Cosine Sim"),
            tooltip=["Concept", "Document Count", "Avg E5 Similarity"]
        ).properties(height=360).configure_view(strokeWidth=0).configure_axis(
            labelColor=TEXT_MUTED, titleColor=TEXT_MUTED, gridColor=BORDER_SUBTLE
        )
        st.altair_chart(chart, use_container_width=True)

    with c_col_tbl:
        st.markdown(
            f"""
            <div class="panel-header">
                <span class="panel-title">Concept Ranking & Policy Taxonomy</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(render_html_concept_table(all_concepts[:10]), unsafe_allow_html=True)

    st.markdown("<div style='margin-top: 24px;'></div>", unsafe_allow_html=True)

    # Concept Drill-Down Explorer
    st.markdown(
        f"""
        <div class="panel-header">
            <span class="panel-title">Concept Document Drill-Down</span>
            <span class="meta-pill">Select Concept to Inspect Related Documents</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    concept_names = [c[0] for c in all_concepts]
    selected_concept = st.selectbox("Select Concept for Deep-Dive", concept_names, index=0)

    drill_params = [selected_concept]
    if lang_filter != "All Languages":
        drill_params.append(lang_code)

    with db.get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute(f"""
            SELECT d.id, d.title, d.source, d.language, c.score, d.sentiment
            FROM concepts c
            JOIN documents d ON c.doc_id = d.id
            WHERE c.concept_name = ? {lang_where}
            ORDER BY c.score DESC
            LIMIT 25
        """, drill_params)
        drill_docs = cursor.fetchall()

    st.markdown(f"Found **{len(drill_docs)} documents** associated with **{selected_concept}** (sorted by E5 similarity score):")

    drill_data = []
    for d in drill_docs:
        drill_data.append({
            "Doc ID": d[0],
            "Document Title": (d[1] or "Government Record")[:65] + ("..." if len(d[1] or "") > 65 else ""),
            "Source Portal": d[2],
            "Language": str(d[3]).upper(),
            "E5 Similarity Score": f"{float(d[4]):.4f}",
            "Sentiment": str(d[5]).capitalize(),
        })

    st.dataframe(pd.DataFrame(drill_data), use_container_width=True, height=340)
