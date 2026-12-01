"""
SentiEdge AI — Named Entity Intelligence Explorer View
"""

import pandas as pd
import altair as alt
import streamlit as st
from src.knowledge.db import KnowledgeBaseDB
from src.dashboard.theme import (
    BG_PANEL, BG_ELEVATED, BORDER_SUBTLE, TEXT_MAIN, TEXT_MUTED,
    ACCENT_PRIMARY, ACCENT_CYAN, STATUS_SUCCESS, get_svg_icon, render_html_entity_table
)


def render_entities_view(db: KnowledgeBaseDB):
    """Render the searchable Entity Intelligence page."""
    st.markdown(
        f"""
        <div style="margin-bottom: 20px;">
            <div style="font-size: 1.4rem; font-weight: 700; color: {TEXT_MAIN}; letter-spacing: -0.02em;">
                Entity Intelligence & Recognition Explorer
            </div>
            <div style="font-size: 0.85rem; color: {TEXT_MUTED}; margin-top: 4px;">
                Explore 15,710 verified named entities identified by <code>Davlan/xlm-roberta-base-ner-hrl</code> across English, Hindi, and Marathi corpora.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Filter Controls
    ef_col1, ef_col2, ef_col3 = st.columns([2, 1, 1])
    with ef_col1:
        search_entity = st.text_input("Search Entity Name", placeholder="e.g. Modi, Maharashtra, New Delhi, Parliament, Ministry...")
    with ef_col2:
        type_filter = st.selectbox("Entity Category", ["All Categories", "PERSON", "ORGANIZATION", "LOCATION"])
    with ef_col3:
        min_mentions = st.slider("Minimum Mentions", 1, 20, 2)

    where_clauses = []
    params = []

    if search_entity.strip():
        where_clauses.append("e.entity_text LIKE ?")
        params.append(f"%{search_entity.strip()}%")

    if type_filter != "All Categories":
        where_clauses.append("e.entity_label = ?")
        params.append(type_filter)

    where_sql = f"WHERE {' AND '.join(where_clauses)}" if where_clauses else ""

    with db.get_connection() as conn:
        cursor = conn.cursor()

        # Type counts
        cursor.execute("SELECT entity_label, COUNT(*) FROM entities GROUP BY entity_label")
        label_counts = dict(cursor.fetchall())

        # Top entities matching filter
        cursor.execute(f"""
            SELECT e.entity_text, e.entity_label, COUNT(e.id) as mentions, COUNT(DISTINCT e.doc_id) as doc_count
            FROM entities e
            {where_sql}
            GROUP BY e.entity_text, e.entity_label
            HAVING mentions >= ?
            ORDER BY mentions DESC
            LIMIT 100
        """, params + [min_mentions])
        matched_entities = cursor.fetchall()

    # Stat Badges
    b1, b2, b3, b4 = st.columns(4)
    b1.metric("Total Entity Mentions", "15,710", "Davlan XLM-R Model")
    b2.metric("Person Entities", f"{label_counts.get('PERSON', 0):,}", "Political & Civic Leaders")
    b3.metric("Organizations", f"{label_counts.get('ORGANIZATION', 0):,}", "Ministries & Departments")
    b4.metric("Locations", f"{label_counts.get('LOCATION', 0):,}", "States, Cities, Regions")

    st.markdown("<div style='margin-top: 20px;'></div>", unsafe_allow_html=True)

    # Distribution Chart and Entity Table
    col_chart, col_table = st.columns([1, 2])

    with col_chart:
        st.markdown(
            f"""
            <div class="panel-header">
                <span class="panel-title">Category Distribution</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        df_labels = pd.DataFrame([
            {"Type": "LOCATION", "Count": label_counts.get("LOCATION", 0), "Color": "#10B981"},
            {"Type": "ORGANIZATION", "Count": label_counts.get("ORGANIZATION", 0), "Color": "#7C3AED"},
            {"Type": "PERSON", "Count": label_counts.get("PERSON", 0), "Color": "#0284C7"},
        ])
        chart_labels = alt.Chart(df_labels).mark_arc(innerRadius=45).encode(
            theta=alt.Theta("Count:Q"),
            color=alt.Color("Color:N", scale=None),
            tooltip=["Type", "Count"]
        ).properties(height=260)
        st.altair_chart(chart_labels, use_container_width=True)

    with col_table:
        st.markdown(
            f"""
            <div class="panel-header">
                <span class="panel-title">Entity Ranking Table ({len(matched_entities)} Results)</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if matched_entities:
            st.markdown(render_html_entity_table([(e[0], e[1], e[2]) for e in matched_entities[:12]]), unsafe_allow_html=True)
        else:
            st.info("No entities match the specified query.")

    st.markdown("<div style='margin-top: 24px;'></div>", unsafe_allow_html=True)

    # Entity Deep Dive Drawer
    if matched_entities:
        st.markdown(
            f"""
            <div class="panel-header">
                <span class="panel-title">Entity Associations & Relational Drill-Down</span>
                <span class="meta-pill">Inspect Co-occurring Documents & Semantic Triples</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        top_names = [e[0] for e in matched_entities[:25]]
        sel_entity = st.selectbox("Select Entity to Inspect", top_names, index=0)

        with db.get_connection() as conn:
            cursor = conn.cursor()

            # Associated documents
            cursor.execute("""
                SELECT d.id, d.title, d.source, d.language, d.sentiment
                FROM documents d
                JOIN entities e ON d.id = e.doc_id
                WHERE e.entity_text = ?
                LIMIT 15
            """, (sel_entity,))
            assoc_docs = cursor.fetchall()

            # Connected relationships
            cursor.execute("""
                SELECT subject, relation, object, evidence
                FROM relationships
                WHERE subject LIKE ? OR object LIKE ?
                LIMIT 10
            """, (f"%{sel_entity}%", f"%{sel_entity}%"))
            assoc_rels = cursor.fetchall()

        col_d, col_r = st.columns(2)
        with col_d:
            st.markdown(f"**Associated Documents ({len(assoc_docs)}):**")
            if assoc_docs:
                doc_list = []
                for d in assoc_docs:
                    doc_list.append({
                        "ID": d[0],
                        "Title": (d[1] or "Record")[:45] + "...",
                        "Source": d[2],
                        "Language": str(d[3]).upper(),
                        "Sentiment": str(d[4]).capitalize(),
                    })
                st.dataframe(pd.DataFrame(doc_list), use_container_width=True, height=220)
            else:
                st.info("No associated documents.")

        with col_r:
            st.markdown(f"**Semantic Relational Triples ({len(assoc_rels)}):**")
            if assoc_rels:
                rel_list = []
                for r in assoc_rels:
                    rel_list.append({
                        "Subject": r[0],
                        "Relation": r[1],
                        "Object": r[2],
                        "Evidence": (r[3] or "")[:60] + "...",
                    })
                st.dataframe(pd.DataFrame(rel_list), use_container_width=True, height=220)
            else:
                st.info("No explicit relational triples found involving this entity.")
