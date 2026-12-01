"""
SentiEdge AI — Enterprise Sidebar Navigation Component
"""

import streamlit as st
from src.dashboard.theme import (
    BG_ELEVATED, BORDER_SUBTLE, TEXT_MAIN, TEXT_MUTED, 
    ACCENT_PRIMARY, get_svg_icon
)

NAV_SECTIONS = [
    "Overview",
    "Article Intelligence",
    "Global Search",
    "Knowledge Graph",
    "Concept Explorer",
    "Entity Explorer",
    "Sentiment Analytics",
    "Keyword & Keyphrase Analysis",
    "Crawling History",
    "Dataset Explorer",
    "System & Model Status",
]


def render_sidebar_nav() -> str:
    """Render the enterprise left navigation sidebar and return the selected section."""
    with st.sidebar:
        # Brand wordmark block with SVG logo badge
        st.markdown(
            f"""
            <div style="padding: 10px 4px 18px 4px; border-bottom: 1px solid {BORDER_SUBTLE}; margin-bottom: 16px;">
                <div style="display: flex; align-items: center; gap: 10px;">
                    <div style="width: 32px; height: 32px; background: linear-gradient(135deg, #1E3A8A 0%, #3B82F6 100%); border: 1px solid #60A5FA; border-radius: 8px; display: flex; align-items: center; justify-content: center; box-shadow: 0 0 12px rgba(59, 130, 246, 0.4);">
                        {get_svg_icon("network", size=18, color="#FFFFFF")}
                    </div>
                    <div>
                        <div style="font-size: 1.12rem; font-weight: 700; color: {TEXT_MAIN}; letter-spacing: -0.02em; line-height: 1.1;">
                            <span style="color: {ACCENT_PRIMARY};">SENTIEDGE</span> AI
                        </div>
                        <div style="font-size: 0.68rem; color: {TEXT_MUTED}; text-transform: uppercase; letter-spacing: 0.08em; margin-top: 2px;">
                            Enterprise v2.4 LTS
                        </div>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            f"""
            <div style="font-size: 0.68rem; font-weight: 700; color: #64748B; text-transform: uppercase; letter-spacing: 0.09em; margin: 8px 4px 6px 4px;">
                Intelligence Modules
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Radio navigation with clean text (no decorative emojis)
        selected = st.radio(
            "Navigation",
            options=NAV_SECTIONS,
            index=0,
            label_visibility="collapsed",
        )

        st.markdown("<div style='margin-top: 24px;'></div>", unsafe_allow_html=True)

        # Telemetry & System Diagnostics card
        st.markdown(
            f"""
            <div style="padding: 12px 14px; background: linear-gradient(180deg, #0F1E33 0%, #0A1424 100%); border: 1px solid #1C2E46; border-radius: 8px; font-size: 0.74rem; color: {TEXT_MUTED};">
                <div style="font-size: 0.66rem; font-weight: 700; color: #64748B; text-transform: uppercase; letter-spacing: 0.08em; margin-bottom: 8px; border-bottom: 1px solid #1C2E46; padding-bottom: 4px;">
                    Cluster Telemetry
                </div>
                <div style="display: flex; justify-content: space-between; margin-bottom: 5px;">
                    <span>Environment</span>
                    <strong style="color: #F1F5FC;">Production</strong>
                </div>
                <div style="display: flex; justify-content: space-between; margin-bottom: 5px;">
                    <span>Corpora</span>
                    <strong style="color: #38C6D9;">EN · HI · MR</strong>
                </div>
                <div style="display: flex; justify-content: space-between; margin-bottom: 5px;">
                    <span>Dense Vector</span>
                    <strong style="color: #4F8CFF;">E5-Base (768d)</strong>
                </div>
                <div style="display: flex; justify-content: space-between; margin-bottom: 5px;">
                    <span>NER & Sent</span>
                    <strong style="color: #A78BFA;">XLM-RoBERTa</strong>
                </div>
                <div style="display: flex; justify-content: space-between;">
                    <span>FastAPI Gateway</span>
                    <span style="color: #34D399; font-weight: 600;">:8000 Healthy</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        return selected
