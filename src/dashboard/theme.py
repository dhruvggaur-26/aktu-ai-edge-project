"""
SentiEdge AI — Enterprise Visual Design System & Theme Engine
Sophisticated dark navy-blue enterprise design system adhering to strict UI/UX standards.
"""

import re
from typing import Any, Dict, List, Optional
import streamlit as st

# Color Palette Constants
BG_MAIN = "#07111F"
BG_SIDEBAR = "#0A1628"
BG_PANEL = "#101E32"
BG_ELEVATED = "#14243A"
ACCENT_PRIMARY = "#4F8CFF"
ACCENT_CYAN = "#38C6D9"
TEXT_MAIN = "#F1F5FC"
TEXT_MUTED = "#94A8C4"
BORDER_SUBTLE = "#22344D"
STATUS_SUCCESS = "#10B981"
STATUS_WARNING = "#F59E0B"
STATUS_DANGER = "#EF4444"

# SVG Lucide Icon Library (No emojis in enterprise interface)
LUCIDE_SVGS = {
    "activity": '<svg xmlns="http://www.w3.org/2000/svg" width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M22 12h-4l-3 9L9 3l-3 9H2"/></svg>',
    "bar-chart": '<svg xmlns="http://www.w3.org/2000/svg" width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><line x1="12" y1="20" x2="12" y2="10"/><line x1="18" y1="20" x2="18" y2="4"/><line x1="6" y1="20" x2="6" y2="16"/></svg>',
    "brain": '<svg xmlns="http://www.w3.org/2000/svg" width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M9.5 2A2.5 2.5 0 0 1 12 4.5v15a2.5 2.5 0 0 1-4.96.44 2.5 2.5 0 0 1-2.96-3.08 3 3 0 0 1-.34-5.58 2.5 2.5 0 0 1 1.32-4.24 2.5 2.5 0 0 1 4.44-2.04z"/><path d="M14.5 2A2.5 2.5 0 0 0 12 4.5v15a2.5 2.5 0 0 0 4.96.44 2.5 2.5 0 0 0 2.96-3.08 3 3 0 0 0 .34-5.58 2.5 2.5 0 0 0-1.32-4.24 2.5 2.5 0 0 0-4.44-2.04z"/></svg>',
    "check-circle": '<svg xmlns="http://www.w3.org/2000/svg" width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/><polyline points="22 4 12 14.01 9 11.01"/></svg>',
    "compass": '<svg xmlns="http://www.w3.org/2000/svg" width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><polygon points="16.24 7.76 14.12 14.12 7.76 16.24 9.88 9.88 16.24 7.76"/></svg>',
    "cpu": '<svg xmlns="http://www.w3.org/2000/svg" width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="4" y="4" width="16" height="16" rx="2" ry="2"/><rect x="9" y="9" width="6" height="6"/><line x1="9" y1="1" x2="9" y2="4"/><line x1="15" y1="1" x2="15" y2="4"/><line x1="9" y1="20" x2="9" y2="23"/><line x1="15" y1="20" x2="15" y2="23"/><line x1="20" y1="9" x2="23" y2="9"/><line x1="20" y1="14" x2="23" y2="14"/><line x1="1" y1="9" x2="4" y2="9"/><line x1="1" y1="14" x2="4" y2="14"/></svg>',
    "database": '<svg xmlns="http://www.w3.org/2000/svg" width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M21 12c0 1.66-4 3-9 3s-9-1.34-9-3"/><path d="M3 5v14c0 1.66 4 3 9 3s9-1.34 9-3V5"/></svg>',
    "download": '<svg xmlns="http://www.w3.org/2000/svg" width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="7 10 12 15 17 10"/><line x1="12" y1="15" x2="12" y2="3"/></svg>',
    "external-link": '<svg xmlns="http://www.w3.org/2000/svg" width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M18 13v6a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h6"/><polyline points="15 3 21 3 21 9"/><line x1="10" y1="14" x2="21" y2="3"/></svg>',
    "file-text": '<svg xmlns="http://www.w3.org/2000/svg" width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><polyline points="14 2 14 8 20 8"/><line x1="16" y1="13" x2="8" y2="13"/><line x1="16" y1="17" x2="8" y2="17"/><polyline points="10 9 9 9 8 9"/></svg>',
    "globe": '<svg xmlns="http://www.w3.org/2000/svg" width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><line x1="2" y1="12" x2="22" y2="12"/><path d="M12 2a15.3 15.3 0 0 1 4 10 15.3 15.3 0 0 1-4 10 15.3 15.3 0 0 1-4-10 15.3 15.3 0 0 1 4-10z"/></svg>',
    "hash": '<svg xmlns="http://www.w3.org/2000/svg" width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><line x1="4" y1="9" x2="20" y2="9"/><line x1="4" y1="15" x2="20" y2="15"/><line x1="10" y1="3" x2="8" y2="21"/><line x1="16" y1="3" x2="14" y2="21"/></svg>',
    "layers": '<svg xmlns="http://www.w3.org/2000/svg" width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polygon points="12 2 2 7 12 12 22 7 12 2"/><polyline points="2 17 12 22 22 17"/><polyline points="2 12 12 17 22 12"/></svg>',
    "network": '<svg xmlns="http://www.w3.org/2000/svg" width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="16" y="16" width="6" height="6" rx="1"/><rect x="2" y="16" width="6" height="6" rx="1"/><rect x="9" y="2" width="6" height="6" rx="1"/><path d="M5 16v-3a1 1 0 0 1 1-1h12a1 1 0 0 1 1 1v3"/><path d="M12 12V8"/></svg>',
    "refresh-cw": '<svg xmlns="http://www.w3.org/2000/svg" width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="23 4 23 10 17 10"/><polyline points="1 20 1 14 7 14"/><path d="M3.51 9a9 9 0 0 1 14.85-3.36L23 10M1 14l4.64 4.36A9 9 0 0 0 20.49 15"/></svg>',
    "search": '<svg xmlns="http://www.w3.org/2000/svg" width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="11" cy="11" r="8"/><line x1="21" y1="21" x2="16.65" y2="16.65"/></svg>',
    "shield": '<svg xmlns="http://www.w3.org/2000/svg" width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/></svg>',
    "tag": '<svg xmlns="http://www.w3.org/2000/svg" width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M20.59 13.41l-7.17 7.17a2 2 0 0 1-2.83 0L2 12V2h10l8.59 8.59a2 2 0 0 1 0 2.82z"/><line x1="7" y1="7" x2="7.01" y2="7"/></svg>',
    "terminal": '<svg xmlns="http://www.w3.org/2000/svg" width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="4 17 10 11 4 5"/><line x1="12" y1="19" x2="20" y2="19"/></svg>',
}


def get_svg_icon(name: str, size: int = 16, color: Optional[str] = None) -> str:
    """Return an inline SVG string for a Lucide icon."""
    template = LUCIDE_SVGS.get(name, LUCIDE_SVGS["activity"])
    c = color or TEXT_MUTED
    return template.format(s=size, c=c)


def inject_enterprise_theme():
    """Inject global CSS rules to apply the dark navy enterprise design system."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');

        /* Root Application Surface & Enterprise Ambient Lighting */
        .stApp {
            background-color: #07111F;
            background-image: 
                radial-gradient(ellipse 90% 60% at 50% -20%, rgba(79, 140, 255, 0.12), transparent 70%),
                radial-gradient(ellipse 60% 40% at 100% 0%, rgba(56, 198, 217, 0.07), transparent 60%),
                radial-gradient(ellipse 50% 30% at 0% 100%, rgba(79, 140, 255, 0.05), transparent 50%);
            background-attachment: fixed;
            color: #F1F5FC;
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            letter-spacing: -0.01em;
        }

        /* Eliminate excessive Streamlit default top and side padding */
        .block-container {
            padding-top: 1rem !important;
            padding-bottom: 2.5rem !important;
            padding-left: 2rem !important;
            padding-right: 2rem !important;
            max-width: 1520px !important;
        }

        /* App Header & Chrome */
        header[data-testid="stHeader"] {
            background-color: transparent !important;
            height: 0 !important;
        }
        .stAppDeployButton { display: none !important; }
        footer { display: none !important; }

        /* Left Navigation Sidebar */
        section[data-testid="stSidebar"] {
            background-color: #081324 !important;
            background-image: linear-gradient(180deg, #091528 0%, #060E1A 100%) !important;
            border-right: 1px solid #1A2B42 !important;
        }
        section[data-testid="stSidebar"] div.stRadio > div {
            gap: 2px;
        }
        /* Hide default round radio circles */
        section[data-testid="stSidebar"] div.stRadio div[role="radiogroup"] > label > div:first-child {
            display: none !important;
        }
        section[data-testid="stSidebar"] div.stRadio div[role="radiogroup"] label {
            color: #94A8C4 !important;
            font-size: 0.85rem !important;
            font-weight: 500 !important;
            padding: 9px 14px !important;
            border-radius: 6px !important;
            border: 1px solid transparent !important;
            border-left: 3px solid transparent !important;
            transition: all 0.15s ease-in-out !important;
            cursor: pointer !important;
            margin-bottom: 2px !important;
        }
        section[data-testid="stSidebar"] div.stRadio div[role="radiogroup"] label:hover {
            background-color: #0F1F35 !important;
            color: #F1F5FC !important;
            border-color: #1A2E49 !important;
            border-left: 3px solid #38C6D9 !important;
        }
        section[data-testid="stSidebar"] div.stRadio div[role="radiogroup"] label[data-checked="true"],
        section[data-testid="stSidebar"] div.stRadio div[role="radiogroup"] label:has(input:checked) {
            background: linear-gradient(90deg, rgba(79, 140, 255, 0.16) 0%, rgba(16, 30, 50, 0.6) 100%) !important;
            color: #FFFFFF !important;
            border-color: #243B5C !important;
            border-left: 3px solid #4F8CFF !important;
            font-weight: 600 !important;
            box-shadow: 0 2px 8px rgba(0, 0, 0, 0.35) !important;
        }

        /* Scrollbars */
        ::-webkit-scrollbar {
            width: 6px;
            height: 6px;
        }
        ::-webkit-scrollbar-track {
            background: #07111F;
        }
        ::-webkit-scrollbar-thumb {
            background: #1E314D;
            border-radius: 4px;
        }
        ::-webkit-scrollbar-thumb:hover {
            background: #4F8CFF;
        }

        /* Typography */
        h1, h2, h3, h4, h5, h6 {
            color: #F1F5FC !important;
            font-family: 'Inter', sans-serif !important;
            font-weight: 600 !important;
            letter-spacing: -0.02em !important;
        }
        p, span, label, div {
            color: #F1F5FC;
        }

        /* Enterprise Top Bar */
        .top-navbar {
            display: flex;
            align-items: center;
            justify-content: space-between;
            padding: 12px 20px;
            background: linear-gradient(180deg, #0F1E33 0%, #0A1424 100%);
            border: 1px solid #1C2E46;
            border-radius: 8px;
            margin-bottom: 20px;
            box-shadow: 0 4px 16px rgba(0, 0, 0, 0.25);
        }
        .brand-title {
            font-size: 1.15rem;
            font-weight: 700;
            color: #F1F5FC;
            letter-spacing: -0.02em;
            display: flex;
            align-items: center;
            gap: 10px;
        }
        .brand-title .brand-accent {
            color: #4F8CFF;
        }
        @keyframes status-pulse {
            0% { opacity: 1; transform: scale(1); }
            50% { opacity: 0.35; transform: scale(1.2); }
            100% { opacity: 1; transform: scale(1); }
        }
        .status-dot {
            width: 8px;
            height: 8px;
            background-color: #10B981;
            border-radius: 50%;
            display: inline-block;
            box-shadow: 0 0 8px rgba(16, 185, 129, 0.6);
            animation: status-pulse 2s infinite ease-in-out;
        }
        .system-pill {
            display: inline-flex;
            align-items: center;
            gap: 7px;
            padding: 4px 11px;
            background-color: rgba(16, 185, 129, 0.12);
            color: #34D399;
            border: 1px solid rgba(16, 185, 129, 0.3);
            border-radius: 9999px;
            font-size: 0.76rem;
            font-weight: 600;
            letter-spacing: 0.03em;
        }
        .meta-pill {
            display: inline-flex;
            align-items: center;
            gap: 6px;
            padding: 4px 11px;
            background-color: #0E1B2E;
            color: #94A8C4;
            border: 1px solid #1C2E46;
            border-radius: 6px;
            font-size: 0.8rem;
            font-weight: 500;
        }

        /* Panels and Cards */
        .enterprise-panel {
            background-color: #0E1B2E;
            border: 1px solid #1C2E46;
            border-radius: 8px;
            padding: 20px;
            margin-bottom: 16px;
        }
        .enterprise-card {
            background-color: #122138;
            border: 1px solid #1C2E46;
            border-radius: 6px;
            padding: 16px;
            margin-bottom: 12px;
        }
        .panel-header {
            display: flex;
            align-items: center;
            justify-content: space-between;
            margin-bottom: 14px;
            padding-bottom: 10px;
            border-bottom: 1px solid #1C2E46;
        }
        .panel-title {
            font-size: 0.9rem;
            font-weight: 600;
            color: #F1F5FC;
            text-transform: uppercase;
            letter-spacing: 0.05em;
        }

        /* Metrics */
        div[data-testid="stMetric"] {
            background: linear-gradient(180deg, #101E32 0%, #0A1424 100%) !important;
            border: 1px solid #1C2E46 !important;
            border-top: 2px solid #4F8CFF !important;
            border-radius: 8px !important;
            padding: 16px 20px !important;
            box-shadow: 0 4px 20px rgba(0, 0, 0, 0.3) !important;
            transition: transform 0.15s ease, border-color 0.15s ease, box-shadow 0.15s ease !important;
        }
        div[data-testid="stMetric"]:hover {
            border-color: #38C6D9 !important;
            box-shadow: 0 6px 24px rgba(0, 0, 0, 0.45) !important;
            transform: translateY(-2px) !important;
        }
        div[data-testid="stMetricLabel"] p {
            color: #94A8C4 !important;
            font-size: 0.76rem !important;
            font-weight: 600 !important;
            text-transform: uppercase !important;
            letter-spacing: 0.06em !important;
        }
        div[data-testid="stMetricValue"] div {
            color: #FFFFFF !important;
            font-size: 1.85rem !important;
            font-weight: 700 !important;
            letter-spacing: -0.03em !important;
            font-variant-numeric: tabular-nums !important;
        }
        div[data-testid="stMetricDelta"] {
            font-size: 0.78rem !important;
            font-weight: 500 !important;
        }

        /* Inputs, Selectboxes, and Radios */
        .stTextInput input, .stSelectbox select, .stTextArea textarea, .stNumberInput input {
            background-color: #0B1626 !important;
            color: #F1F5FC !important;
            border: 1px solid #1C2E46 !important;
            border-radius: 6px !important;
            font-family: 'Inter', sans-serif !important;
            font-size: 0.88rem !important;
            box-shadow: inset 0 1px 3px rgba(0, 0, 0, 0.25) !important;
        }
        .stTextInput input:focus, .stSelectbox select:focus, .stTextArea textarea:focus, .stNumberInput input:focus {
            border-color: #4F8CFF !important;
            box-shadow: 0 0 0 2px rgba(79, 140, 255, 0.25) !important;
        }
        div[data-baseweb="select"] > div {
            background-color: #0B1626 !important;
            border: 1px solid #1C2E46 !important;
            color: #F1F5FC !important;
            border-radius: 6px !important;
        }
        div[data-baseweb="popover"], div[data-baseweb="menu"], ul[role="listbox"] {
            background-color: #0D192B !important;
            border: 1px solid #223A5B !important;
            border-radius: 8px !important;
            box-shadow: 0 8px 30px rgba(0, 0, 0, 0.5) !important;
        }
        li[role="option"] {
            color: #C8D7EC !important;
            font-size: 0.86rem !important;
        }
        li[role="option"]:hover, li[role="option"][aria-selected="true"] {
            background-color: #14253D !important;
            color: #FFFFFF !important;
        }

        /* Segmented Capsule Tabs */
        div[data-baseweb="tab-list"] {
            gap: 4px !important;
            background-color: #091322 !important;
            padding: 5px !important;
            border-radius: 8px !important;
            border: 1px solid #1C2D44 !important;
            margin-bottom: 20px !important;
        }
        button[data-baseweb="tab"] {
            background-color: transparent !important;
            border-radius: 6px !important;
            color: #8CA0BA !important;
            font-weight: 500 !important;
            font-size: 0.85rem !important;
            padding: 8px 16px !important;
            border: 1px solid transparent !important;
            transition: all 0.15s ease !important;
        }
        button[data-baseweb="tab"]:hover {
            color: #F1F5FC !important;
            background-color: #101E32 !important;
        }
        button[data-baseweb="tab"][aria-selected="true"] {
            background: linear-gradient(180deg, #14243A 0%, #0E1A2C 100%) !important;
            color: #FFFFFF !important;
            font-weight: 600 !important;
            border: 1px solid #223A5B !important;
            box-shadow: 0 2px 8px rgba(0, 0, 0, 0.3) !important;
        }
        div[data-baseweb="tab-highlight"], div[data-baseweb="tab-border"] {
            display: none !important;
        }

        /* Buttons */
        .stButton button {
            background: linear-gradient(135deg, #3B82F6 0%, #1D4ED8 100%) !important;
            color: #FFFFFF !important;
            font-weight: 600 !important;
            font-size: 0.88rem !important;
            border-radius: 6px !important;
            border: 1px solid #60A5FA !important;
            padding: 8px 20px !important;
            box-shadow: 0 2px 10px rgba(59, 130, 246, 0.3) !important;
            transition: all 0.15s ease-in-out !important;
        }
        .stButton button:hover {
            background: linear-gradient(135deg, #4F8CFF 0%, #2563EB 100%) !important;
            box-shadow: 0 4px 16px rgba(79, 140, 255, 0.45) !important;
            transform: translateY(-1px) !important;
        }
        .stButton button:active {
            transform: translateY(0px) !important;
        }

        /* Expanders */
        div[data-testid="stExpander"] {
            background-color: #0E1B2E !important;
            border: 1px solid #1C2E46 !important;
            border-radius: 8px !important;
            margin-bottom: 12px !important;
            overflow: hidden !important;
        }
        div[data-testid="stExpander"] summary {
            color: #F1F5FC !important;
            font-weight: 600 !important;
            font-size: 0.92rem !important;
            padding: 12px 16px !important;
        }
        div[data-testid="stExpander"] summary:hover {
            background-color: #122238 !important;
        }

        /* DataFrames & Tables */
        div[data-testid="stDataFrame"] {
            border: 1px solid #1C2E46 !important;
            border-radius: 8px !important;
            background-color: #0E1B2E !important;
        }

        /* Alert / Info Boxes */
        div.stAlert {
            background-color: #0E1B2E !important;
            border: 1px solid #1C2E46 !important;
            border-radius: 6px !important;
            color: #F1F5FC !important;
        }

        /* Badge Pills */
        .badge {
            display: inline-block;
            padding: 3px 8px;
            border-radius: 4px;
            font-size: 0.74rem;
            font-weight: 600;
            letter-spacing: 0.02em;
            margin-right: 4px;
            margin-bottom: 4px;
        }
        .badge-primary { background-color: rgba(79, 140, 255, 0.16); color: #60A5FA; border: 1px solid rgba(79, 140, 255, 0.35); }
        .badge-cyan { background-color: rgba(56, 198, 217, 0.16); color: #38C6D9; border: 1px solid rgba(56, 198, 217, 0.35); }
        .badge-success { background-color: rgba(16, 185, 129, 0.16); color: #34D399; border: 1px solid rgba(16, 185, 129, 0.35); }
        .badge-warning { background-color: rgba(245, 158, 11, 0.16); color: #FBBF24; border: 1px solid rgba(245, 158, 11, 0.35); }
        .badge-danger { background-color: rgba(239, 68, 68, 0.16); color: #F87171; border: 1px solid rgba(239, 68, 68, 0.35); }
        .badge-neutral { background-color: #122138; color: #94A8C4; border: 1px solid #1C2E46; }

        /* Entity Semantic Badges */
        .badge-person { background-color: rgba(2, 132, 199, 0.18); color: #38BDF8; border: 1px solid rgba(2, 132, 199, 0.4); }
        .badge-org { background-color: rgba(124, 58, 237, 0.18); color: #A78BFA; border: 1px solid rgba(124, 58, 237, 0.4); }
        .badge-loc { background-color: rgba(16, 185, 129, 0.18); color: #34D399; border: 1px solid rgba(16, 185, 129, 0.4); }
        .badge-date { background-color: rgba(245, 158, 11, 0.18); color: #FBBF24; border: 1px solid rgba(245, 158, 11, 0.4); }
        .badge-other { background-color: rgba(236, 72, 153, 0.18); color: #F472B6; border: 1px solid rgba(236, 72, 153, 0.4); }

        /* In-Situ Document Entity Highlighting */
        .doc-reader-body {
            background-color: #0A1424;
            border: 1px solid #1C2E46;
            border-radius: 8px;
            padding: 24px;
            line-height: 1.85;
            font-size: 0.96rem;
            color: #F1F5FC;
            max-height: 560px;
            overflow-y: auto;
            white-space: pre-wrap;
            word-break: break-word;
        }
        mark.ent-mark {
            padding: 2px 6px;
            border-radius: 4px;
            font-weight: 500;
            display: inline-block;
            margin: 1px;
            line-height: 1.4;
        }
        mark.ent-person { background-color: rgba(2, 132, 199, 0.22); color: #BAE6FD; border-bottom: 2px solid #0284C7; }
        mark.ent-org { background-color: rgba(124, 58, 237, 0.22); color: #DDD6FE; border-bottom: 2px solid #7C3AED; }
        mark.ent-loc { background-color: rgba(16, 185, 129, 0.22); color: #A7F3D0; border-bottom: 2px solid #10B981; }
        mark.ent-date { background-color: rgba(245, 158, 11, 0.22); color: #FDE68A; border-bottom: 2px solid #F59E0B; }
        mark.ent-other { background-color: rgba(236, 72, 153, 0.22); color: #FBCFE8; border-bottom: 2px solid #EC4899; }
        .ent-tag {
            font-size: 0.65rem;
            text-transform: uppercase;
            font-weight: 700;
            margin-left: 4px;
            opacity: 0.85;
            vertical-align: super;
        }

        /* Stage Stepper */
        .stepper-container {
            display: flex;
            align-items: center;
            justify-content: space-between;
            margin: 20px 0;
            padding: 14px 18px;
            background-color: #0E1B2E;
            border: 1px solid #1C2E46;
            border-radius: 8px;
        }
        .step-item {
            display: flex;
            align-items: center;
            gap: 8px;
            font-size: 0.82rem;
            color: #94A8C4;
        }
        .step-item.active {
            color: #4F8CFF;
            font-weight: 600;
        }
        .step-item.completed {
            color: #10B981;
            font-weight: 600;
        }
        .step-num {
            width: 22px;
            height: 22px;
            border-radius: 50%;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 0.72rem;
            font-weight: 700;
            border: 1px solid #1C2E46;
            background-color: #122138;
        }
        .step-item.completed .step-num {
            background-color: #10B981;
            color: #FFFFFF;
            border-color: #10B981;
        }
        .step-item.active .step-num {
            background-color: #4F8CFF;
            color: #FFFFFF;
            border-color: #4F8CFF;
        }
        .step-divider {
            flex: 1;
            height: 1px;
            background-color: #1C2E46;
            margin: 0 12px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def highlight_entities_in_text(text: str, entities: List[Dict[str, Any]]) -> str:
    """Safely replace recognized named entities with color-coded marks."""
    if not text or not entities:
        return text or ""

    import html
    escaped_text = html.escape(text)

    # Sort entities longest text first to prevent substring overlap
    sorted_ents = sorted(
        entities,
        key=lambda e: len(str(e.get("text", ""))),
        reverse=True,
    )

    placeholders = {}
    for i, ent in enumerate(sorted_ents):
        ent_str = ent.get("text", "").strip()
        if not ent_str or len(ent_str) < 2:
            continue

        raw_label = str(ent.get("label", "ENTITY")).upper()
        if "PER" in raw_label:
            css_class = "ent-person"
            disp_label = "PER"
        elif "ORG" in raw_label:
            css_class = "ent-org"
            disp_label = "ORG"
        elif "LOC" in raw_label:
            css_class = "ent-loc"
            disp_label = "LOC"
        elif "DATE" in raw_label:
            css_class = "ent-date"
            disp_label = "DATE"
        else:
            css_class = "ent-other"
            disp_label = raw_label[:4]

        marker = f"__SENTIEDGE_ENT_{i}__"
        esc_ent = html.escape(ent_str)

        pattern = re.compile(rf"(?<!\w){re.escape(esc_ent)}(?!\w)", re.IGNORECASE)
        if pattern.search(escaped_text):
            placeholders[marker] = (
                f'<mark class="ent-mark {css_class}">{esc_ent}'
                f'<span class="ent-tag">{disp_label}</span></mark>'
            )
            escaped_text = pattern.sub(marker, escaped_text)

    for marker, replacement in placeholders.items():
        escaped_text = escaped_text.replace(marker, replacement)

    return escaped_text


def generate_executive_dossier_html(
    doc_id: str,
    title: str,
    text: str,
    source: str,
    language: str,
    nlp: Dict[str, Any],
) -> str:
    """Generate standalone printable A4 executive briefing document."""
    import html

    sentiment_info = nlp.get("sentiment", {})
    sent = sentiment_info.get("sentiment", "neutral").capitalize()
    conf = float(sentiment_info.get("confidence", 0.0))

    sent_color = "#10B981" if sent == "Positive" else ("#EF4444" if sent == "Negative" else "#64748B")

    ents = nlp.get("ner", {}).get("entities", [])
    ent_rows = ""
    for e in ents[:12]:
        ent_rows += f"<tr><td><strong>{html.escape(e.get('text', ''))}</strong></td><td>{html.escape(e.get('label', ''))}</td><td>{float(e.get('confidence', 0.0))*100:.1f}%</td></tr>"

    concepts = nlp.get("concepts", {}).get("concepts", [])
    concept_tags = "".join(
        [f"<span style='display:inline-block; margin:2px; padding:3px 8px; background:#F1F5F9; border-radius:4px; font-size:12px; font-weight:600;'>{html.escape(c.get('concept', ''))} ({float(c.get('score', 0.0)):.2f})</span>" for c in concepts[:8]]
    ) or "None Tagged"

    rels = nlp.get("semantic", {}).get("relationships", [])
    rel_rows = ""
    for r in rels[:8]:
        rel_rows += f"<tr><td><strong>{html.escape(r.get('subject', ''))}</strong></td><td>[{html.escape(r.get('relation', ''))}]</td><td><strong>{html.escape(r.get('object', ''))}</strong></td><td><em>\"{html.escape(r.get('evidence', ''))}\"</em></td></tr>"

    annotated = highlight_entities_in_text(text, ents)

    return f"""<!DOCTYPE html>
<html>
<head>
    <meta charset="utf-8">
    <title>Executive Dossier — {html.escape(doc_id)}</title>
    <style>
        body {{ font-family: 'Inter', -apple-system, sans-serif; margin: 30px; color: #1E293B; background: #FFFFFF; font-size: 13px; line-height: 1.6; }}
        .header {{ border-bottom: 2px solid #0F172A; padding-bottom: 12px; margin-bottom: 20px; display: flex; justify-content: space-between; align-items: flex-end; }}
        .doc-title {{ font-size: 20px; font-weight: 700; color: #0F172A; margin: 0 0 6px 0; }}
        .meta-grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; background: #F8FAFC; border: 1px solid #E2E8F0; padding: 14px; border-radius: 6px; margin-bottom: 20px; }}
        .meta-item label {{ font-size: 10px; font-weight: 700; text-transform: uppercase; color: #64748B; display: block; }}
        .meta-item value {{ font-size: 14px; font-weight: 600; color: #0F172A; }}
        .section-heading {{ font-size: 13px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.05em; color: #334155; border-bottom: 1px solid #CBD5E1; padding-bottom: 4px; margin-top: 24px; margin-bottom: 10px; }}
        table {{ width: 100%; border-collapse: collapse; font-size: 12px; margin-bottom: 14px; }}
        th, td {{ border: 1px solid #E2E8F0; padding: 6px 10px; text-align: left; }}
        th {{ background: #F1F5F9; font-weight: 600; color: #475569; }}
        .text-body {{ background: #FAFAFA; border: 1px solid #E2E8F0; border-radius: 6px; padding: 16px; font-size: 13px; line-height: 1.8; white-space: pre-wrap; }}
        mark.ent-mark {{ padding: 1px 4px; border-radius: 3px; font-weight: 600; }}
        mark.ent-person {{ background: #DBEAFE; color: #1E40AF; }}
        mark.ent-org {{ background: #EDE9FE; color: #5B21B6; }}
        mark.ent-loc {{ background: #D1FAE5; color: #065F46; }}
        mark.ent-date {{ background: #FEF3C7; color: #92400E; }}
        .print-btn {{ background: #0F172A; color: #FFF; padding: 8px 14px; border: none; border-radius: 4px; font-weight: 600; cursor: pointer; }}
        @media print {{ .no-print {{ display: none; }} body {{ margin: 0; }} }}
    </style>
</head>
<body>
    <div class="header">
        <div>
            <div style="font-size: 11px; font-weight: 700; color: #64748B; text-transform: uppercase; letter-spacing: 0.05em;">SentiEdge AI — Intelligence Briefing Dossier</div>
            <h1 class="doc-title">{html.escape(title or doc_id)}</h1>
        </div>
        <div style="text-align: right; font-size: 11px; color: #64748B;">
            Doc ID: <strong>{html.escape(doc_id)}</strong><br>
            Classification: <strong>OFFICIAL / UNCLASSIFIED</strong>
        </div>
    </div>
    <div class="meta-grid">
        <div class="meta-item"><label>Source Portal</label><value>{html.escape(source or 'Web Crawl')}</value></div>
        <div class="meta-item"><label>Language</label><value>{html.escape(language.upper())}</value></div>
        <div class="meta-item"><label>Sentiment (Cardiff)</label><value style="color: {sent_color};">{sent} ({conf*100:.1f}%)</value></div>
        <div class="meta-item"><label>Entities Identified</label><value>{len(ents)}</value></div>
    </div>
    <div class="section-heading">Policy & Governance Concepts (intfloat/multilingual-e5-base)</div>
    <div style="margin-bottom: 14px;">{concept_tags}</div>
    <div class="section-heading">Identified Named Entities (Davlan/xlm-roberta-base-ner-hrl)</div>
    <table>
        <thead><tr><th>Entity String</th><th>Type</th><th>Confidence</th></tr></thead>
        <tbody>{ent_rows or '<tr><td colspan="3">No entities detected</td></tr>'}</tbody>
    </table>
    <div class="section-heading">Semantic Knowledge Triples (Subject — Relation — Object)</div>
    <table>
        <thead><tr><th>Subject</th><th>Relation</th><th>Object</th><th>Evidentiary Clause</th></tr></thead>
        <tbody>{rel_rows or '<tr><td colspan="4">No explicit semantic relationships detected</td></tr>'}</tbody>
    </table>
    <div class="section-heading">In-Situ Annotated Official Content</div>
    <div class="text-body">{annotated}</div>
</body>
</html>"""


def render_html_entity_table(entities: List[tuple]) -> str:
    """Render a high-end enterprise data table for named entities with visual data bars."""
    if not entities:
        return '<div style="padding:16px; color:#94A8C4; font-size:0.85rem;">No entities found matching filters.</div>'

    import html
    max_cnt = max([e[2] for e in entities]) if entities else 1

    rows_html = []
    for rank, (ent_text, ent_label, cnt) in enumerate(entities, 1):
        lbl = str(ent_label).upper()
        if "PER" in lbl:
            badge_cls = "badge-person"
            disp_lbl = "PERSON"
            bar_color = "linear-gradient(90deg, #0284C7 0%, #38BDF8 100%)"
        elif "ORG" in lbl:
            badge_cls = "badge-org"
            disp_lbl = "ORGANIZATION"
            bar_color = "linear-gradient(90deg, #7C3AED 0%, #A78BFA 100%)"
        elif "LOC" in lbl:
            badge_cls = "badge-loc"
            disp_lbl = "LOCATION"
            bar_color = "linear-gradient(90deg, #059669 0%, #34D399 100%)"
        else:
            badge_cls = "badge-other"
            disp_lbl = lbl[:6]
            bar_color = "linear-gradient(90deg, #2563EB 0%, #60A5FA 100%)"

        pct = max(8, int((cnt / max_cnt) * 100))

        rows_html.append(f"""
        <tr style="border-bottom: 1px solid #1A2E49; transition: background 0.15s ease;">
            <td style="padding: 10px 12px; width: 36px; color: #64748B; font-weight: 600; font-size: 0.78rem;">#{rank}</td>
            <td style="padding: 10px 12px; font-weight: 600; color: #F1F5FC; font-size: 0.88rem;">{html.escape(str(ent_text))}</td>
            <td style="padding: 10px 12px; width: 120px;"><span class="badge {badge_cls}">{disp_lbl}</span></td>
            <td style="padding: 10px 12px; width: 180px;">
                <div style="background: #0B1626; border-radius: 4px; height: 7px; overflow: hidden; width: 100%;">
                    <div style="background: {bar_color}; width: {pct}%; height: 100%; border-radius: 4px;"></div>
                </div>
            </td>
            <td style="padding: 10px 14px; text-align: right; font-weight: 700; color: #F1F5FC; font-size: 0.86rem; font-variant-numeric: tabular-nums;">{cnt:,}</td>
        </tr>
        """)

    return f"""
    <div style="background-color: #0E1B2E; border: 1px solid #1C2E46; border-radius: 8px; overflow: hidden; margin-top: 4px;">
        <table style="width: 100%; border-collapse: collapse; font-family: 'Inter', sans-serif;">
            <thead>
                <tr style="background: #0A1424; border-bottom: 1px solid #1C2E46;">
                    <th style="padding: 10px 12px; text-align: left; color: #8CA0BA; font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.06em;">Rank</th>
                    <th style="padding: 10px 12px; text-align: left; color: #8CA0BA; font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.06em;">Entity String</th>
                    <th style="padding: 10px 12px; text-align: left; color: #8CA0BA; font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.06em;">Category</th>
                    <th style="padding: 10px 12px; text-align: left; color: #8CA0BA; font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.06em;">Relative Frequency</th>
                    <th style="padding: 10px 14px; text-align: right; color: #8CA0BA; font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.06em;">Mentions</th>
                </tr>
            </thead>
            <tbody>
                {''.join(rows_html)}
            </tbody>
        </table>
    </div>
    """


def render_html_concept_table(concepts: List[tuple]) -> str:
    """Render a high-end enterprise data table for discovered concepts with visual bars."""
    if not concepts:
        return '<div style="padding:16px; color:#94A8C4; font-size:0.85rem;">No concepts found matching filters.</div>'

    import html
    max_cnt = max([c[1] for c in concepts]) if concepts else 1

    rows_html = []
    for rank, (c_name, cnt) in enumerate(concepts, 1):
        pct = max(8, int((cnt / max_cnt) * 100))
        rows_html.append(f"""
        <tr style="border-bottom: 1px solid #1A2E49; transition: background 0.15s ease;">
            <td style="padding: 10px 12px; width: 36px; color: #64748B; font-weight: 600; font-size: 0.78rem;">#{rank}</td>
            <td style="padding: 10px 12px; font-weight: 600; color: #F1F5FC; font-size: 0.88rem;">{html.escape(str(c_name))}</td>
            <td style="padding: 10px 12px; width: 110px;"><span class="badge badge-cyan">TAXONOMY</span></td>
            <td style="padding: 10px 12px; width: 180px;">
                <div style="background: #0B1626; border-radius: 4px; height: 7px; overflow: hidden; width: 100%;">
                    <div style="background: linear-gradient(90deg, #F59E0B 0%, #FBBF24 100%); width: {pct}%; height: 100%; border-radius: 4px;"></div>
                </div>
            </td>
            <td style="padding: 10px 14px; text-align: right; font-weight: 700; color: #F1F5FC; font-size: 0.86rem; font-variant-numeric: tabular-nums;">{cnt:,}</td>
        </tr>
        """)

    return f"""
    <div style="background-color: #0E1B2E; border: 1px solid #1C2E46; border-radius: 8px; overflow: hidden; margin-top: 4px;">
        <table style="width: 100%; border-collapse: collapse; font-family: 'Inter', sans-serif;">
            <thead>
                <tr style="background: #0A1424; border-bottom: 1px solid #1C2E46;">
                    <th style="padding: 10px 12px; text-align: left; color: #8CA0BA; font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.06em;">Rank</th>
                    <th style="padding: 10px 12px; text-align: left; color: #8CA0BA; font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.06em;">Concept Definition</th>
                    <th style="padding: 10px 12px; text-align: left; color: #8CA0BA; font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.06em;">Type</th>
                    <th style="padding: 10px 12px; text-align: left; color: #8CA0BA; font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.06em;">Coverage</th>
                    <th style="padding: 10px 14px; text-align: right; color: #8CA0BA; font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.06em;">Occurrences</th>
                </tr>
            </thead>
            <tbody>
                {''.join(rows_html)}
            </tbody>
        </table>
    </div>
    """


def render_html_recent_table(records: List[tuple]) -> str:
    """Render a high-end enterprise ledger of recent document ingestion records."""
    if not records:
        return '<div style="padding:16px; color:#94A8C4; font-size:0.85rem;">No recent records.</div>'

    import html
    rows_html = []
    for r in records:
        doc_id = r[0]
        title = (r[1] or "Administrative Communication")[:60] + ("..." if len(r[1] or "") > 60 else "")
        source = r[2] or "Government Web"
        lang = str(r[3] or "en").upper()
        sent = str(r[4] or "neutral").capitalize()
        conf = float(r[5] or 0.0) * 100
        date = r[6] or "—"

        if sent == "Positive":
            s_badge = f'<span class="badge badge-success">POSITIVE ({conf:.0f}%)</span>'
        elif sent == "Negative":
            s_badge = f'<span class="badge badge-danger">NEGATIVE ({conf:.0f}%)</span>'
        else:
            s_badge = f'<span class="badge badge-neutral">NEUTRAL ({conf:.0f}%)</span>'

        rows_html.append(f"""
        <tr style="border-bottom: 1px solid #1A2E49; transition: background 0.15s ease;">
            <td style="padding: 10px 12px; font-weight: 700; color: #4F8CFF; font-size: 0.78rem; font-family: monospace;">{html.escape(doc_id)}</td>
            <td style="padding: 10px 12px; font-weight: 500; color: #F1F5FC; font-size: 0.85rem;">{html.escape(title)}</td>
            <td style="padding: 10px 12px; color: #94A8C4; font-size: 0.82rem;">{html.escape(source)}</td>
            <td style="padding: 10px 12px;"><span class="meta-pill" style="padding: 2px 8px; font-size: 0.72rem;">{lang}</span></td>
            <td style="padding: 10px 12px;">{s_badge}</td>
            <td style="padding: 10px 14px; text-align: right; color: #64748B; font-size: 0.78rem; font-family: monospace;">{html.escape(date)}</td>
        </tr>
        """)

    return f"""
    <div style="background-color: #0E1B2E; border: 1px solid #1C2E46; border-radius: 8px; overflow: hidden; margin-top: 4px;">
        <table style="width: 100%; border-collapse: collapse; font-family: 'Inter', sans-serif;">
            <thead>
                <tr style="background: #0A1424; border-bottom: 1px solid #1C2E46;">
                    <th style="padding: 10px 12px; text-align: left; color: #8CA0BA; font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.06em;">Doc ID</th>
                    <th style="padding: 10px 12px; text-align: left; color: #8CA0BA; font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.06em;">Title / Subject</th>
                    <th style="padding: 10px 12px; text-align: left; color: #8CA0BA; font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.06em;">Source Agency</th>
                    <th style="padding: 10px 12px; text-align: left; color: #8CA0BA; font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.06em;">Language</th>
                    <th style="padding: 10px 12px; text-align: left; color: #8CA0BA; font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.06em;">Sentiment Analysis</th>
                    <th style="padding: 10px 14px; text-align: right; color: #8CA0BA; font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.06em;">Timestamp</th>
                </tr>
            </thead>
            <tbody>
                {''.join(rows_html)}
            </tbody>
        </table>
    </div>
    """
