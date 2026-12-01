"""
SentiEdge AI — Premium Global Search Experience View
"""

import streamlit as st
import pandas as pd
try:
    from src.knowledge.search import SearchEngine
except ImportError:
    from src.knowledge.search import KnowledgeSearchEngine as SearchEngine
from src.knowledge.db import KnowledgeBaseDB
from src.dashboard.theme import (
    BG_PANEL, BG_ELEVATED, BORDER_SUBTLE, TEXT_MAIN, TEXT_MUTED,
    ACCENT_PRIMARY, ACCENT_CYAN, STATUS_SUCCESS, STATUS_WARNING, STATUS_DANGER,
    highlight_entities_in_text, generate_executive_dossier_html, get_svg_icon
)


def render_search_view(search_engine: SearchEngine, db: KnowledgeBaseDB):
    """Render the enterprise global search interface with dense vector and faceted indexing."""
    st.markdown(
        f"""
        <div style="margin-bottom: 20px;">
            <div style="font-size: 1.4rem; font-weight: 700; color: {TEXT_MAIN}; letter-spacing: -0.02em;">
                Global Knowledge Search & Retrieval
            </div>
            <div style="font-size: 0.85rem; color: {TEXT_MUTED}; margin-top: 4px;">
                Execute cross-lingual semantic vector search across English, Hindi, and Marathi, or filter through multi-criteria faceted indexing.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Search Mode & Facet Controls
    f_col1, f_col2, f_col3, f_col4 = st.columns([1.6, 1, 1.2, 1])
    with f_col1:
        search_mode = st.radio(
            "Search Engine Mode",
            ["Dense Semantic Vector (E5)", "Standard Faceted Index"],
            horizontal=True,
        )
    with f_col2:
        filter_lang = st.selectbox("Language Filter", ["All Languages", "en", "hi", "mr"])
    with f_col3:
        filter_source = st.selectbox(
            "Source Portal",
            ["All Sources", "Lok Bhavan Maharashtra", "PIB", "News On AIR", "PM India", "DD News", "MyScheme", "MahaSamvad"],
        )
    with f_col4:
        filter_sentiment = st.selectbox("Sentiment Rating", ["All Ratings", "positive", "neutral", "negative"])

    # Prominent Search Bar
    search_query = st.text_input(
        "Search Query",
        placeholder="Search articles, entities, concepts, schemes, or natural language questions in English, Hindi, or Marathi...",
        label_visibility="collapsed",
    )

    st.markdown(
        f"""
        <div style="display:flex; justify-content:space-between; align-items:center; margin-top:6px; margin-bottom:18px; font-size:0.75rem; color:{TEXT_MUTED};">
            <span>Examples: "solar pump subsidy for farmers", "डिजिटल इंडिया मिशन", "शेतकऱ्यांना पीक विमा आणि कर्जमाफी"</span>
            <span>Shortcut: Press Enter to execute</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Execute Search
    lang_val = filter_lang if filter_lang != "All Languages" else None
    src_val = filter_source if filter_source != "All Sources" else None
    sent_val = filter_sentiment if filter_sentiment != "All Ratings" else None

    if search_mode == "Dense Semantic Vector (E5)":
        if search_query.strip():
            with st.spinner("Computing query embeddings via intfloat/multilingual-e5-base..."):
                records = search_engine.semantic_search(
                    query=search_query.strip(),
                    limit=25,
                    language=lang_val,
                )
                if src_val:
                    records = [d for d in records if d.get("source") == src_val]
                if sent_val:
                    records = [d for d in records if d.get("sentiment") == sent_val]
                total_matches = len(records)
                st.info(f"Dense Vector Match (E5): Found {total_matches} semantically relevant records across multilingual embeddings.")
        else:
            res = search_engine.search(
                query="",
                language=lang_val,
                source=src_val,
                sentiment=sent_val,
                limit=25,
            )
            records = res["records"]
            total_matches = res["total_matches"]
            st.markdown(f"**Knowledge Base Catalog:** Displaying {len(records)} of {total_matches:,} documents")
    else:
        with st.spinner("Searching SQLite multi-criteria index..."):
            query_output = search_engine.search(
                query=search_query,
                language=lang_val,
                source=src_val,
                sentiment=sent_val,
                limit=25,
            )
            records = query_output["records"]
            total_matches = query_output["total_matches"]
            st.markdown(f"**Faceted Search:** Found {total_matches:,} matching records (Displaying top {len(records)})")

    # Render Results Cards
    if not records:
        st.info("No documents found matching the search criteria.")
        return

    for doc in records:
        sent = str(doc.get("sentiment", "neutral")).capitalize()
        conf = float(doc.get("sentiment_confidence", 0.0) or 0.0)
        s_cls = "badge-success" if sent == "Positive" else ("badge-danger" if sent == "Negative" else "badge-neutral")

        sem_badge = ""
        if "semantic_score" in doc and doc["semantic_score"] is not None:
            score_val = float(doc["semantic_score"]) * 100
            sem_badge = f'<span class="badge badge-primary">Match: {score_val:.1f}%</span>'

        doc_nlp = doc.get("nlp_results", {})
        doc_ents = doc_nlp.get("ner", {}).get("entities", []) if isinstance(doc_nlp, dict) else []

        with st.expander(f"[{doc['id']}] {doc.get('title') or 'Government Press Release'} · {doc.get('source')} ({str(doc.get('language', '')).upper()})"):
            c_m1, c_m2 = st.columns([3, 1])
            with c_m1:
                st.markdown(
                    f"""
                    <div style="font-size:0.82rem; color:{TEXT_MUTED}; margin-bottom:6px;">
                        <strong>Source:</strong> {doc.get('source')} &nbsp;·&nbsp; 
                        <strong>Category:</strong> {doc.get('category')} &nbsp;·&nbsp; 
                        <strong>Date:</strong> {doc.get('date_collected') or '—'}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                if doc.get("url"):
                    st.markdown(f"Official Source URL: [{doc['url']}]({doc['url']})")
            with c_m2:
                st.markdown(
                    f"""
                    <div style="text-align:right;">
                        <span class="badge {s_cls}">{sent.upper()} ({conf*100:.0f}%)</span>
                        {sem_badge}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            # Excerpt snippet with contextual highlight
            text_preview = (doc.get("text", "") or "")[:260].strip() + "..."
            st.markdown(
                f"""
                <div style="background:#091424; border-left:3px solid #4F8CFF; padding:10px 14px; border-radius:4px; font-size:0.85rem; color:#CBD5E1; margin:8px 0 12px 0; line-height:1.6;">
                    {text_preview}
                </div>
                """,
                unsafe_allow_html=True,
            )

            if doc_ents:
                ent_badges = " ".join([
                    f'<span class="badge badge-primary">{e.get("text")}</span>'
                    for e in doc_ents[:8]
                ])
                st.markdown(f'<div style="margin-bottom:14px;"><strong style="font-size:0.75rem; color:#8CA0BA; text-transform:uppercase; margin-right:8px;">Extracted Entities:</strong>{ent_badges}</div>', unsafe_allow_html=True)

            st.markdown("<hr style='border-color:#1C2E46; margin:12px 0;'>", unsafe_allow_html=True)

            r_tab1, r_tab2, r_tab3, r_tab4 = st.tabs([
                "In-Situ Reader",
                "Cleaned Text",
                "Executive Dossier",
                "Entities & Concepts",
            ])

            with r_tab1:
                annotated = highlight_entities_in_text(doc.get("text", ""), doc_ents)
                st.markdown(f'<div class="doc-reader-body" style="max-height:300px;">{annotated}</div>', unsafe_allow_html=True)

            with r_tab2:
                st.text_area("Full Document Text", doc.get("text", ""), height=220, disabled=True, key=f"txt_{doc['id']}")

            with r_tab3:
                dossier_html = generate_executive_dossier_html(
                    doc_id=doc["id"],
                    title=doc.get("title", ""),
                    text=doc.get("text", ""),
                    source=doc.get("source", ""),
                    language=doc.get("language", "en"),
                    nlp=doc_nlp if isinstance(doc_nlp, dict) else {},
                )
                import streamlit.components.v1 as components
                components.html(dossier_html, height=350, scrolling=True)

            with r_tab4:
                col_e, col_c = st.columns(2)
                with col_e:
                    st.markdown("**Identified Entities:**")
                    if doc_ents:
                        st.write(", ".join([f"{e.get('text')} [{e.get('label')}]" for e in doc_ents[:8]]))
                    else:
                        st.write("No entities detected.")
                with col_c:
                    st.markdown("**Mapped Policy Concepts:**")
                    c_list = doc_nlp.get("concepts", {}).get("concepts", []) if isinstance(doc_nlp, dict) else []
                    if c_list:
                        st.write(", ".join([c.get("concept") for c in c_list]))
                    else:
                        st.write("No concepts tagged.")
