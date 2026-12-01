"""
SentiEdge AI — Crawling & Ingestion History View
"""

import pandas as pd
import streamlit as st
from src.knowledge.db import KnowledgeBaseDB
from src.dashboard.theme import (
    BG_PANEL, BG_ELEVATED, BORDER_SUBTLE, TEXT_MAIN, TEXT_MUTED,
    ACCENT_PRIMARY, STATUS_SUCCESS, get_svg_icon
)


def render_crawling_history_view(db: KnowledgeBaseDB):
    """Render the Crawling & Ingestion History management interface."""
    st.markdown(
        f"""
        <div style="margin-bottom: 20px;">
            <div style="font-size: 1.4rem; font-weight: 700; color: {TEXT_MAIN}; letter-spacing: -0.02em;">
                Crawling & Ingestion Audit Log
            </div>
            <div style="font-size: 0.85rem; color: {TEXT_MUTED}; margin-top: 4px;">
                Audit log tracking web crawling jobs, content extraction pipelines, text normalization, and knowledge base insertion status.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with db.get_connection() as conn:
        cursor = conn.cursor()

        # Ingestion by portal
        cursor.execute("SELECT source, COUNT(*), MIN(date_collected), MAX(date_collected) FROM documents GROUP BY source ORDER BY COUNT(*) DESC")
        portal_stats = cursor.fetchall()

        # Recent crawls
        cursor.execute("""
            SELECT id, title, source, url, language, date_collected, length(text) as char_len, sentiment
            FROM documents
            ORDER BY id DESC
            LIMIT 50
        """)
        recent_crawls = cursor.fetchall()

    # Portal Summaries
    st.markdown(
        f"""
        <div class="panel-header">
            <span class="panel-title">Government Portal Crawl Manifests</span>
            <span class="meta-pill">{len(portal_stats)} Ingestion Endpoints</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    import html
    max_p = max([p[1] for p in portal_stats]) if portal_stats else 1
    p_rows = []
    for p in portal_stats:
        pct = max(10, int((p[1] / max_p) * 100))
        p_rows.append(f"""
        <tr style="border-bottom: 1px solid #1A2E49; transition: background 0.15s ease;">
            <td style="padding: 10px 12px; font-weight: 600; color: #F1F5FC; font-size: 0.88rem;">{html.escape(p[0] or 'Unknown')}</td>
            <td style="padding: 10px 12px; width: 200px;">
                <div style="background: #0B1626; border-radius: 4px; height: 7px; overflow: hidden; width: 100%;">
                    <div style="background: linear-gradient(90deg, #3B82F6 0%, #38C6D9 100%); width: {pct}%; height: 100%; border-radius: 4px;"></div>
                </div>
            </td>
            <td style="padding: 10px 14px; text-align: right; font-weight: 700; color: #F1F5FC; font-size: 0.86rem; font-variant-numeric: tabular-nums;">{p[1]:,}</td>
            <td style="padding: 10px 12px; color: #94A8C4; font-size: 0.8rem; font-family: monospace;">{html.escape(p[2] or '—')}</td>
            <td style="padding: 10px 12px; color: #94A8C4; font-size: 0.8rem; font-family: monospace;">{html.escape(p[3] or '—')}</td>
            <td style="padding: 10px 12px;"><span class="system-pill" style="padding: 2px 8px; font-size: 0.72rem;"><span class="status-dot"></span> INDEXED</span></td>
        </tr>
        """)

    st.markdown(
        f"""
        <div style="background-color: #0E1B2E; border: 1px solid #1C2E46; border-radius: 8px; overflow: hidden; margin-top: 4px;">
            <table style="width: 100%; border-collapse: collapse; font-family: 'Inter', sans-serif;">
                <thead>
                    <tr style="background: #0A1424; border-bottom: 1px solid #1C2E46;">
                        <th style="padding: 10px 12px; text-align: left; color: #8CA0BA; font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.06em;">Portal / Endpoint</th>
                        <th style="padding: 10px 12px; text-align: left; color: #8CA0BA; font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.06em;">Volume Proportion</th>
                        <th style="padding: 10px 14px; text-align: right; color: #8CA0BA; font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.06em;">Harvested Records</th>
                        <th style="padding: 10px 12px; text-align: left; color: #8CA0BA; font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.06em;">Earliest Ingest</th>
                        <th style="padding: 10px 12px; text-align: left; color: #8CA0BA; font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.06em;">Latest Ingest</th>
                        <th style="padding: 10px 12px; text-align: left; color: #8CA0BA; font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.06em;">Verification</th>
                    </tr>
                </thead>
                <tbody>
                    {''.join(p_rows)}
                </tbody>
            </table>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("<div style='margin-top: 24px;'></div>", unsafe_allow_html=True)

    # Detailed Audit Log Table
    st.markdown(
        f"""
        <div class="panel-header">
            <span class="panel-title">Recent Ingested Article Ledger</span>
            <span class="meta-pill">50 Most Recent Records</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c_table = []
    for r in recent_crawls:
        c_table.append({
            "Doc ID": r[0],
            "Article Title": (r[1] or "Record")[:50] + "...",
            "Source Portal": r[2],
            "Target URL": r[3] or "—",
            "Language": str(r[4]).upper(),
            "Harvested Date": r[5] or "—",
            "Text Volume": f"{r[6]:,} chars",
            "Sentiment Polarity": str(r[7]).capitalize(),
            "Pipeline Status": "COMPLETED",
        })

    st.dataframe(pd.DataFrame(c_table), use_container_width=True, height=380)
