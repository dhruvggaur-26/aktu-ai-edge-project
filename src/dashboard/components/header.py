"""
SentiEdge AI — Enterprise Top Navigation Header Component
"""

import streamlit as st
from src.dashboard.theme import (
    BG_PANEL, BORDER_SUBTLE, TEXT_MAIN, TEXT_MUTED, 
    ACCENT_PRIMARY, STATUS_SUCCESS, get_svg_icon
)


def render_top_header(current_section: str, total_docs: int = 1204):
    """Render the enterprise top bar with brand identity, live status, and section breadcrumb."""
    st.markdown(
        f"""
        <div class="top-navbar">
            <div style="display: flex; align-items: center; gap: 16px;">
                <div class="brand-title">
                    <span class="brand-accent">SENTIEDGE</span> AI
                    <span style="font-size: 0.72rem; font-weight: 600; color: {TEXT_MUTED}; border-left: 1px solid {BORDER_SUBTLE}; padding-left: 12px; letter-spacing: 0.08em; text-transform: uppercase;">
                        Enterprise Intelligence
                    </span>
                </div>
                <div style="font-size: 0.82rem; color: {TEXT_MUTED}; display: flex; align-items: center; gap: 7px;">
                    <span style="color: #4F8CFF; opacity: 0.7;">/</span>
                    <span style="color: {TEXT_MAIN}; font-weight: 600; letter-spacing: -0.01em;">{current_section}</span>
                </div>
            </div>
            <div style="display: flex; align-items: center; gap: 10px;">
                <div class="meta-pill" style="display: none; @media (min-width: 900px) {{ display: inline-flex; }}">
                    <span style="color: #4F8CFF; font-weight: 600; font-family: monospace;">Ctrl+K</span>
                    <span>Search</span>
                </div>
                <div class="meta-pill">
                    {get_svg_icon("database", size=13, color=TEXT_MUTED)}
                    <span>{total_docs:,} Records</span>
                </div>
                <div class="meta-pill">
                    {get_svg_icon("cpu", size=13, color="#38C6D9")}
                    <span style="color: #E2E8F0;">E5-Base 768d</span>
                </div>
                <div class="system-pill">
                    <span class="status-dot"></span>
                    <span>Live :8000</span>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
