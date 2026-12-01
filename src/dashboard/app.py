"""
SentiEdge AI — Enterprise Intelligence Platform
Main Application Shell & Navigation Dispatcher
"""

import sys
from pathlib import Path

# Add project root to sys.path
root_dir = Path(__file__).resolve().parent.parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

import streamlit as st
from src.knowledge.db import KnowledgeBaseDB
try:
    from src.knowledge.search import SearchEngine
except ImportError:
    from src.knowledge.search import KnowledgeSearchEngine as SearchEngine
from src.dashboard.theme import inject_enterprise_theme
from src.dashboard.components.header import render_top_header
from src.dashboard.components.sidebar import render_sidebar_nav

# Views
from src.dashboard.views.overview import render_overview_view
from src.dashboard.views.article_intelligence import render_article_intelligence_view
from src.dashboard.views.search import render_search_view
from src.dashboard.views.knowledge_graph import render_knowledge_graph_view
from src.dashboard.views.concepts import render_concepts_view
from src.dashboard.views.entities import render_entities_view
from src.dashboard.views.sentiment import render_sentiment_view
from src.dashboard.views.keywords import render_keywords_view
from src.dashboard.views.crawling_history import render_crawling_history_view
from src.dashboard.views.dataset import render_dataset_view
from src.dashboard.views.system_status import render_system_status_view

# Page Config
st.set_page_config(
    page_title="SentiEdge AI — Enterprise Intelligence Platform",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def load_db() -> KnowledgeBaseDB:
    """Initialize and cache the SQLite Knowledge Base manager."""
    return KnowledgeBaseDB()


@st.cache_resource
def load_search(_db_instance: KnowledgeBaseDB) -> SearchEngine:
    """Initialize and cache the Search Engine (lexical + dense E5 vector retrieval)."""
    return SearchEngine(_db_instance)


def main():
    # 1. Apply Enterprise Design System (Dark Navy Palette, Inter typography, clean SVGs)
    inject_enterprise_theme()

    # 2. Initialize Core Services
    db = load_db()
    search_engine = load_search(db)

    # 3. Render Sidebar Navigation (No emojis, clean text)
    selected_section = render_sidebar_nav()

    # 4. Render Enterprise Top Bar
    with db.get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM documents")
        total_doc_count = cursor.fetchone()[0]

    render_top_header(current_section=selected_section, total_docs=total_doc_count)

    # 5. Route to Active View
    if selected_section == "Overview":
        render_overview_view(db)
    elif selected_section == "Article Intelligence":
        render_article_intelligence_view()
    elif selected_section == "Global Search":
        render_search_view(search_engine, db)
    elif selected_section == "Knowledge Graph":
        render_knowledge_graph_view(db)
    elif selected_section == "Concept Explorer":
        render_concepts_view(db)
    elif selected_section == "Entity Explorer":
        render_entities_view(db)
    elif selected_section == "Sentiment Analytics":
        render_sentiment_view(db)
    elif selected_section == "Keyword & Keyphrase Analysis":
        render_keywords_view(db)
    elif selected_section == "Crawling History":
        render_crawling_history_view(db)
    elif selected_section == "Dataset Explorer":
        render_dataset_view(db)
    elif selected_section == "System & Model Status":
        render_system_status_view(db)


if __name__ == "__main__":
    main()
