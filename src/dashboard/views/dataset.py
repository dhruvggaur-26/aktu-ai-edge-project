"""
SentiEdge AI — Dataset Explorer View
"""

import json
import pandas as pd
import streamlit as st
from src.knowledge.db import KnowledgeBaseDB
from src.dashboard.theme import (
    BG_PANEL, BG_ELEVATED, BORDER_SUBTLE, TEXT_MAIN, TEXT_MUTED,
    ACCENT_PRIMARY, STATUS_SUCCESS, get_svg_icon, render_html_recent_table
)


def render_dataset_view(db: KnowledgeBaseDB):
    """Render the Dataset Explorer for inspecting, paginating, and exporting knowledge base records."""
    st.markdown(
        f"""
        <div style="margin-bottom: 20px;">
            <div style="font-size: 1.4rem; font-weight: 700; color: {TEXT_MAIN}; letter-spacing: -0.02em;">
                Dataset Explorer & Document Catalog
            </div>
            <div style="font-size: 0.85rem; color: {TEXT_MUTED}; margin-top: 4px;">
                Direct interface to browse, filter, and inspect all 1,204 verified government intelligence records in SQLite.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Filter & Search Bar
    d_col1, d_col2, d_col3, d_col4 = st.columns([2, 1, 1, 1])
    with d_col1:
        search_kw = st.text_input("Search Text or Title", placeholder="Type keywords, ministries, schemes...")
    with d_col2:
        sel_lang = st.selectbox("Language", ["All", "en", "hi", "mr"])
    with d_col3:
        sel_sent = st.selectbox("Sentiment", ["All", "positive", "neutral", "negative"])
    with d_col4:
        page_size = st.selectbox("Page Size", [25, 50, 100], index=0)

    where_clauses = []
    params = []

    if search_kw.strip():
        where_clauses.append("(title LIKE ? OR text LIKE ?)")
        kw = f"%{search_kw.strip()}%"
        params.extend([kw, kw])

    if sel_lang != "All":
        where_clauses.append("language = ?")
        params.append(sel_lang)

    if sel_sent != "All":
        where_clauses.append("sentiment = ?")
        params.append(sel_sent)

    where_sql = f"WHERE {' AND '.join(where_clauses)}" if where_clauses else ""

    with db.get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute(f"SELECT COUNT(*) FROM documents {where_sql}", params)
        total_matched = cursor.fetchone()[0]

    # Pagination controls
    total_pages = max(1, (total_matched + page_size - 1) // page_size)
    page_col1, page_col2 = st.columns([1, 4])
    with page_col1:
        current_page = st.number_input("Page", min_value=1, max_value=total_pages, value=1, step=1)
    offset = (current_page - 1) * page_size

    with page_col2:
        st.markdown(
            f"""
            <div style="padding-top:28px; font-size:0.85rem; color:{TEXT_MUTED};">
                Showing records <strong>{offset + 1}</strong> to <strong>{min(offset + page_size, total_matched)}</strong> of <strong>{total_matched:,}</strong> total records.
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Fetch page records
    with db.get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute(f"""
            SELECT id, title, source, url, language, category, date_collected, sentiment, sentiment_confidence, length(text)
            FROM documents
            {where_sql}
            ORDER BY id ASC
            LIMIT ? OFFSET ?
        """, params + [page_size, offset])
        rows = cursor.fetchall()

    if rows:
        table_rows = [(r[0], r[1], r[2], r[4], r[7], r[8], r[6]) for r in rows]
        st.markdown(render_html_recent_table(table_rows), unsafe_allow_html=True)
    else:
        st.info("No records found matching filters.")

    # Record Detail Inspector
    st.markdown("<div style='margin-top: 24px;'></div>", unsafe_allow_html=True)
    st.markdown(
        f"""
        <div class="panel-header">
            <span class="panel-title">Document Inspection Drawer</span>
            <span class="meta-pill">Inspect Single Document & Associated NLP Payloads</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    doc_id_input = st.text_input("Enter Document ID to Inspect", placeholder="e.g. MYSCHEME_EN_001, LOKBHAVAN_MR_010, PIB_HI_025...")
    if doc_id_input.strip():
        doc = db.get_document(doc_id_input.strip())
        if doc:
            st.markdown(f"#### [{doc['id']}] {doc.get('title') or 'Government Document'}")
            st.markdown(f"**Source Portal:** `{doc.get('source')}` &nbsp;|&nbsp; **Language:** `{str(doc.get('language')).upper()}` &nbsp;|&nbsp; **Sentiment:** `{str(doc.get('sentiment')).capitalize()}`")
            if doc.get("url"):
                st.markdown(f"**Source URL:** [{doc['url']}]({doc['url']})")

            st.text_area("Full Cleaned Text", doc.get("text", ""), height=220, disabled=True)
            if doc.get("nlp_results"):
                with st.expander("Raw NLP Analytics JSON"):
                    st.json(doc["nlp_results"])
        else:
            st.error(f"Document '{doc_id_input.strip()}' not found in Knowledge Base.")
