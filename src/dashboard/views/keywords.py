"""
SentiEdge AI — Keyword & Keyphrase Analysis View
"""

import pandas as pd
import altair as alt
import streamlit as st
from src.knowledge.db import KnowledgeBaseDB
from src.dashboard.theme import (
    BG_PANEL, BG_ELEVATED, BORDER_SUBTLE, TEXT_MAIN, TEXT_MUTED,
    ACCENT_PRIMARY, ACCENT_CYAN, STATUS_SUCCESS, get_svg_icon
)


def render_keywords_view(db: KnowledgeBaseDB):
    """Render the Keyword (YAKE) and Keyphrase (BGE Reranker) Analytics interface."""
    st.markdown(
        f"""
        <div style="margin-bottom: 20px;">
            <div style="font-size: 1.4rem; font-weight: 700; color: {TEXT_MAIN}; letter-spacing: -0.02em;">
                Keyword & Keyphrase Lexical Analytics
            </div>
            <div style="font-size: 0.85rem; color: {TEXT_MUTED}; margin-top: 4px;">
                Unsupervised statistical term extraction via YAKE and cross-encoder relevance scoring via <code>BAAI/bge-reranker-v2-m3</code> across English, Hindi, and Marathi.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    k_col1, k_col2 = st.columns([2, 1])
    with k_col1:
        search_kw = st.text_input("Filter Keywords", placeholder="Search extracted keywords or keyphrases...")
    with k_col2:
        min_occ = st.slider("Minimum Occurrences", 2, 50, 5)

    where_kw = ""
    params = []
    if search_kw.strip():
        where_kw = "WHERE keyword LIKE ?"
        params.append(f"%{search_kw.strip()}%")

    with db.get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute(f"""
            SELECT keyword, COUNT(*) as doc_count, ROUND(AVG(score), 4) as avg_salience
            FROM keywords
            {where_kw}
            GROUP BY keyword
            HAVING doc_count >= ?
            ORDER BY doc_count DESC
            LIMIT 50
        """, params + [min_occ])
        top_kws = cursor.fetchall()

    if not top_kws:
        st.info("No keywords match the query.")
        return

    df_kw = pd.DataFrame(top_kws, columns=["Keyword", "Occurrences", "Avg Salience Score"])

    # Ranked Bar Chart
    chart_kw = alt.Chart(df_kw.head(20)).mark_bar(cornerRadius=4).encode(
        x=alt.X("Occurrences:Q", title="Document Frequency"),
        y=alt.Y("Keyword:N", sort="-x", title=None),
        color=alt.value(ACCENT_PRIMARY),
        tooltip=["Keyword", "Occurrences", "Avg Salience Score"]
    ).properties(height=420).configure_view(strokeWidth=0).configure_axis(
        labelColor=TEXT_MUTED, titleColor=TEXT_MUTED, gridColor=BORDER_SUBTLE
    )
    st.altair_chart(chart_kw, use_container_width=True)

    st.markdown("<div style='margin-top: 24px;'></div>", unsafe_allow_html=True)

    # Keywords Data Table with Drilldown
    st.markdown(
        f"""
        <div class="panel-header">
            <span class="panel-title">Extracted Lexical Term Ledger</span>
            <span class="meta-pill">Top 50 Salient Terms</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    import html
    max_k = max([k[1] for k in top_kws]) if top_kws else 1
    k_rows = []
    for rank, k in enumerate(top_kws[:20], 1):
        pct = max(10, int((k[1] / max_k) * 100))
        k_rows.append(f"""
        <tr style="border-bottom: 1px solid #1A2E49; transition: background 0.15s ease;">
            <td style="padding: 9px 12px; width: 36px; color: #64748B; font-weight: 600; font-size: 0.78rem;">#{rank}</td>
            <td style="padding: 9px 12px; font-weight: 600; color: #F1F5FC; font-size: 0.86rem;">{html.escape(str(k[0]))}</td>
            <td style="padding: 9px 12px; width: 110px;"><span class="badge badge-primary">SALIENCE</span></td>
            <td style="padding: 9px 12px; width: 180px;">
                <div style="background: #0B1626; border-radius: 4px; height: 6px; overflow: hidden; width: 100%;">
                    <div style="background: linear-gradient(90deg, #4F8CFF 0%, #38C6D9 100%); width: {pct}%; height: 100%; border-radius: 4px;"></div>
                </div>
            </td>
            <td style="padding: 9px 14px; text-align: right; font-weight: 700; color: #F1F5FC; font-size: 0.85rem; font-variant-numeric: tabular-nums;">{k[1]:,}</td>
            <td style="padding: 9px 14px; text-align: right; color: #94A8C4; font-size: 0.8rem; font-family: monospace;">{k[2]:.4f}</td>
        </tr>
        """)

    st.markdown(
        f"""
        <div style="background-color: #0E1B2E; border: 1px solid #1C2E46; border-radius: 8px; overflow: hidden; margin-top: 4px; margin-bottom: 20px;">
            <table style="width: 100%; border-collapse: collapse; font-family: 'Inter', sans-serif;">
                <thead>
                    <tr style="background: #0A1424; border-bottom: 1px solid #1C2E46;">
                        <th style="padding: 9px 12px; text-align: left; color: #8CA0BA; font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.06em;">Rank</th>
                        <th style="padding: 9px 12px; text-align: left; color: #8CA0BA; font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.06em;">Lexical Term</th>
                        <th style="padding: 9px 12px; text-align: left; color: #8CA0BA; font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.06em;">Metric</th>
                        <th style="padding: 9px 12px; text-align: left; color: #8CA0BA; font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.06em;">Corpus Distribution</th>
                        <th style="padding: 9px 14px; text-align: right; color: #8CA0BA; font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.06em;">Doc Count</th>
                        <th style="padding: 9px 14px; text-align: right; color: #8CA0BA; font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.06em;">Avg Salience</th>
                    </tr>
                </thead>
                <tbody>
                    {''.join(k_rows)}
                </tbody>
            </table>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Keyword Drill-down
    st.markdown("##### Inspect Documents Associated with Keyword")
    kw_choices = [k[0] for k in top_kws[:25]]
    selected_kw = st.selectbox("Select Term", kw_choices, index=0)

    with db.get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("""
            SELECT d.id, d.title, d.source, d.language, k.score
            FROM keywords k
            JOIN documents d ON k.doc_id = d.id
            WHERE k.keyword = ?
            ORDER BY k.score ASC
            LIMIT 15
        """, (selected_kw,))
        kw_docs = cursor.fetchall()

    if kw_docs:
        kw_doc_list = []
        for r in kw_docs:
            kw_doc_list.append({
                "Doc ID": r[0],
                "Title": (r[1] or "Record")[:65] + "...",
                "Source Portal": r[2],
                "Language": str(r[3]).upper(),
                "YAKE Score (Lower = More Salient)": f"{float(r[4]):.4f}",
            })
        st.dataframe(pd.DataFrame(kw_doc_list), use_container_width=True)
