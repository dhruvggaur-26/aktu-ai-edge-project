"""
SentiEdge AI — Article Intelligence Workspace View
Live Web Crawler & Unified Multi-Aspect AI Analytics Engine
"""

import json
import time
import pandas as pd
import streamlit as st
from src.dashboard.theme import (
    BG_PANEL, BG_ELEVATED, BORDER_SUBTLE, TEXT_MAIN, TEXT_MUTED,
    ACCENT_PRIMARY, ACCENT_CYAN, STATUS_SUCCESS, STATUS_WARNING, STATUS_DANGER,
    highlight_entities_in_text, generate_executive_dossier_html, get_svg_icon
)
from src.dashboard.components.graph_widget import render_enterprise_graph


def render_article_intelligence_view():
    """Render the article intelligence workspace for live URL crawling and text analytics."""
    st.markdown(
        f"""
        <div style="margin-bottom: 20px;">
            <div style="font-size: 1.4rem; font-weight: 700; color: {TEXT_MAIN}; letter-spacing: -0.02em;">
                Article Intelligence Workspace
            </div>
            <div style="font-size: 0.85rem; color: {TEXT_MUTED}; margin-top: 4px;">
                Ingest live web articles from government portals or analyze administrative text through the 6-stage NLP pipeline.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    input_mode = st.radio(
        "Input Mode",
        ["Live Web URL Crawler", "Direct Text Console"],
        horizontal=True,
    )

    if input_mode == "Live Web URL Crawler":
        sample_choice = st.selectbox(
            "Quick-Fill Verified Government URL (or enter custom URL below)",
            [
                "Custom URL",
                "https://pib.gov.in/PressReleasePage.aspx?PRID=2010123 (PIB EV Industry Synergy)",
                "https://pib.gov.in/PressReleasePage.aspx?PRID=2323710 (PIB Kalam Floral Tributes)",
                "https://newsonair.gov.in/News?title=Cabinet-approves (News on AIR)",
            ],
            index=0,
        )

        preset_url = ""
        if sample_choice != "Custom URL":
            preset_url = sample_choice.split()[0]

        c_col1, c_col2 = st.columns([3, 1])
        with c_col1:
            crawl_url = st.text_input(
                "Target Web Article URL",
                value=preset_url,
                placeholder="https://pib.gov.in/... or any official government portal URL",
            )
        with c_col2:
            st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
            run_btn = st.button("Extract & Analyze Article", use_container_width=True)

        st.markdown(
            f"""
            <div style="font-size: 0.78rem; color: {TEXT_MUTED}; margin-bottom: 16px;">
                Verified endpoints: <code>pib.gov.in</code> · <code>pmindia.gov.in</code> · <code>newsonair.gov.in</code> · <code>mahasamvad.in</code>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if run_btn:
            if not crawl_url.strip():
                st.warning("Please specify a valid web URL.")
            elif not (crawl_url.startswith("http://") or crawl_url.startswith("https://")):
                st.error("Invalid URL format. Must start with http:// or https://")
            else:
                progress_container = st.empty()
                progress_container.markdown(
                    """
                    <div class="stepper-container">
                        <div class="step-item active"><span class="step-num">1</span> Validating URL</div>
                        <div class="step-divider"></div>
                        <div class="step-item"><span class="step-num">2</span> Fetching HTML</div>
                        <div class="step-divider"></div>
                        <div class="step-item"><span class="step-num">3</span> Content Cleaning</div>
                        <div class="step-divider"></div>
                        <div class="step-item"><span class="step-num">4</span> Language & Tokens</div>
                        <div class="step-divider"></div>
                        <div class="step-item"><span class="step-num">5</span> Multi-Aspect NLP</div>
                        <div class="step-divider"></div>
                        <div class="step-item"><span class="step-num">6</span> Knowledge Indexing</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                try:
                    try:
                        from src.data.crawler import crawl_and_process_url as crawl_and_extract
                    except ImportError:
                        from src.data.crawler import crawl_and_extract
                    t0 = time.time()
                    res = crawl_and_extract(url=crawl_url.strip(), save_to_db=True)
                    t_crawl = (time.time() - t0) * 1000

                    st.session_state["last_crawl_res"] = res
                    st.session_state["last_crawl_time"] = t_crawl

                    progress_container.markdown(
                        f"""
                        <div class="stepper-container">
                            <div class="step-item completed"><span class="step-num">✓</span> Validated</div>
                            <div class="step-divider"></div>
                            <div class="step-item completed"><span class="step-num">✓</span> Fetched</div>
                            <div class="step-divider"></div>
                            <div class="step-item completed"><span class="step-num">✓</span> Cleaned</div>
                            <div class="step-divider"></div>
                            <div class="step-item completed"><span class="step-num">✓</span> Tokenized</div>
                            <div class="step-divider"></div>
                            <div class="step-item completed"><span class="step-num">✓</span> Analyzed</div>
                            <div class="step-divider"></div>
                            <div class="step-item completed"><span class="step-num">✓</span> Indexed</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    st.success(f"Article crawled, analyzed, and committed to Knowledge Base in {t_crawl:.1f} ms.")
                except Exception as exc:
                    st.error(f"Extraction failed: {exc}")

    else:
        # Direct Text Input Console
        sample_texts = {
            "English Policy": (
                "Prime Minister Narendra Modi announced the expansion of the PM Surya Ghar Muft Bijli Yojana "
                "in New Delhi. The Ministry of New and Renewable Energy will provide financial subsidies "
                "to over one crore households across India."
            ),
            "Hindi Press Release": (
                "प्रधानमंत्री नरेंद्र मोदी ने नई दिल्ली में पीएम सूर्य घर मुफ्त बिजली योजना का विस्तार किया। "
                "नवीन एवं नवीकरणीय ऊर्जा मंत्रालय देश भर के एक करोड़ से अधिक परिवारों को सौर ऊर्जा सब्सिडी प्रदान करेगा।"
            ),
            "Marathi Release": (
                "पंतप्रधान नरेंद्र मोदी यांनी नवी दिल्ली येथे पीएम सूर्य घर मोफत वीज योजनेची घोषणा केली. "
                "नवीन आणि नवीकरणीय ऊर्जा मंत्रालय देशभरातील एक कोटीहून अधिक कुटुंबांना सौर ऊर्जेसाठी अनुदान देईल."
            ),
        }

        sel_preset = st.selectbox("Select Sample Press Release or Enter Custom Text", list(sample_texts.keys()))
        t_col1, t_col2 = st.columns([3, 1])
        with t_col1:
            in_title = st.text_input("Article Title", "Government Policy Communication")
            in_text = st.text_area("Administrative Content", sample_texts[sel_preset], height=140)
        with t_col2:
            in_dept = st.selectbox("Department", ["Ministry of Power", "Ministry of Agriculture", "Finance Ministry", "General Administration"])
            in_lang = st.selectbox("Detected Script", ["Auto-Detect", "en", "hi", "mr"])
            st.markdown("<div style='height: 14px;'></div>", unsafe_allow_html=True)
            analyze_btn = st.button("Run Multi-Aspect NLP", use_container_width=True)

        if analyze_btn and in_text.strip():
            with st.spinner("Processing through Davlan NER, Cardiff Sentiment, Multilingual E5, and BGE Reranker..."):
                from src.nlp.pipeline import process_record
                from src.data.language_detect import detect_text_language
                from src.knowledge.db import KnowledgeBaseDB

                det_lang = in_lang if in_lang != "Auto-Detect" else detect_text_language(in_text)
                payload = {
                    "ID": f"LIVE_{int(time.time())}",
                    "Title": in_title,
                    "Text": in_text,
                    "Department": in_dept,
                    "Source": "Console Ingestion",
                    "Category": "Policy Analysis",
                    "Language": det_lang,
                }
                t0 = time.time()
                res_rec = process_record(payload)
                t_latency = (time.time() - t0) * 1000

                # Commit to DB
                try:
                    KnowledgeBaseDB().insert_record(res_rec)
                except Exception:
                    pass

                # Synthesize visual graph nodes & edges
                nlp_out = res_rec.get("nlp_results", {})
                v_nodes = [{"id": payload["ID"], "label": payload["Title"][:30], "type": "document", "category": "DOC"}]
                v_edges = []
                for e in nlp_out.get("ner", {}).get("entities", [])[:15]:
                    e_t = e.get("text", "").strip()
                    if e_t:
                        v_nodes.append({"id": e_t, "label": e_t, "type": "entity", "category": e.get("label", "ENTITY")})
                        v_edges.append({"source": payload["ID"], "target": e_t, "label": "mentions"})
                for c in nlp_out.get("concepts", {}).get("concepts", []):
                    c_n = c.get("concept", "").strip()
                    if c_n:
                        v_nodes.append({"id": c_n, "label": c_n, "type": "concept", "category": "CONCEPT"})
                        v_edges.append({"source": payload["ID"], "target": c_n, "label": "has_concept"})
                for r in nlp_out.get("semantic", {}).get("relationships", []):
                    if r.get("subject") and r.get("object"):
                        v_edges.append({"source": r["subject"], "target": r["object"], "label": r.get("relation", "")})

                st.session_state["last_crawl_res"] = {
                    "module1_ingestion": {
                        "id": payload["ID"],
                        "title": payload["Title"],
                        "source": in_dept,
                        "language": det_lang,
                        "raw_characters": len(in_text),
                        "cleaned_characters": len(in_text),
                        "tokens_count": len(in_text.split()),
                        "cleaned_text": in_text,
                        "raw_text": in_text,
                        "tokens": in_text.split()[:50],
                    },
                    "module2_analytics": nlp_out,
                    "full_record_json": res_rec,
                    "neo4j_cypher": "",
                    "visual_graph": {"nodes": v_nodes, "edges": v_edges},
                }
                st.session_state["last_crawl_time"] = t_latency
                st.success(f"Analysis completed in {t_latency:.1f} ms.")

    # Render Results Section if available
    if "last_crawl_res" in st.session_state:
        res = st.session_state["last_crawl_res"]
        m1 = res.get("module1_ingestion", {})
        nlp = res.get("module2_analytics", {})
        vis_g = res.get("visual_graph", {})
        full_json = res.get("full_record_json", {})
        t_time = st.session_state.get("last_crawl_time", 120.0)

        st.markdown("<div style='margin-top: 24px;'></div>", unsafe_allow_html=True)
        st.markdown(
            f"""
            <div class="panel-header">
                <span class="panel-title">Analysis Dossier & Entity Visualizer</span>
                <span class="meta-pill">Latency: {t_time:.1f} ms</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Metrics cards
        m_c1, m_c2, m_c3, m_c4 = st.columns(4)
        m_c1.metric("Language Detected", str(m1.get("language", "en")).upper(), f"Source: {m1.get('source', '')}")
        m_c2.metric("Cleaned Volume", f"{m1.get('cleaned_characters', 0):,} chars", f"{m1.get('tokens_count', 0)} tokens")
        m_c3.metric("Entities Extracted", f"{len(nlp.get('ner', {}).get('entities', []))}", "Davlan XLM-R")
        m_c4.metric(
            "Sentiment (Cardiff)",
            f"{nlp.get('sentiment', {}).get('sentiment', 'neutral').capitalize()}",
            f"{float(nlp.get('sentiment', {}).get('confidence', 0.0))*100:.1f}% confidence"
        )

        tabs = st.tabs([
            "In-Situ Reader",
            "Knowledge Graph",
            "Named Entities",
            "Discovered Concepts",
            "Semantic Triples",
            "Keywords & Keyphrases",
            "Executive Dossier",
            "Preprocessing & Tokens",
            "Raw JSON Payload",
        ])

        c_text = m1.get("cleaned_text") or full_json.get("Text", "")
        ents = nlp.get("ner", {}).get("entities", [])

        # Tab 1: In-Situ Reader
        with tabs[0]:
            st.markdown(
                """
                <div style="font-size: 0.85rem; color: #94A8C4; margin-bottom: 12px;">
                    Read extracted text with entity highlights: 
                    <span class="badge badge-person">PERSON</span>
                    <span class="badge badge-org">ORGANIZATION</span>
                    <span class="badge badge-loc">LOCATION</span>
                    <span class="badge badge-date">DATE</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
            annotated_html = highlight_entities_in_text(c_text, ents)
            st.markdown(f'<div class="doc-reader-body">{annotated_html}</div>', unsafe_allow_html=True)

        # Tab 2: Graph
        with tabs[1]:
            st.markdown("##### Interactive Subgraph of Extracted Knowledge")
            if vis_g.get("nodes"):
                render_enterprise_graph(vis_g["nodes"], vis_g["edges"], height=480)
            else:
                st.info("No relational nodes generated.")

        # Tab 3: Named Entities
        with tabs[2]:
            st.markdown("##### Extracted Named Entities (Davlan/xlm-roberta-base-ner-hrl)")
            if ents:
                badges = []
                for e in ents:
                    lbl = str(e.get("label", "ENTITY")).upper()
                    b_cls = "badge-person" if "PER" in lbl else ("badge-org" if "ORG" in lbl else ("badge-loc" if "LOC" in lbl else "badge-date"))
                    badges.append(f'<span class="badge {b_cls}"><strong>{e.get("text")}</strong> [{lbl}] ({float(e.get("confidence", 0.0))*100:.0f}%)</span>')
                st.markdown("".join(badges), unsafe_allow_html=True)
                st.markdown("<br>", unsafe_allow_html=True)
                st.dataframe(pd.DataFrame(ents), use_container_width=True)
            else:
                st.info("No entities detected.")

        # Tab 4: Concepts
        with tabs[3]:
            st.markdown("##### Discovered Concepts (intfloat/multilingual-e5-base)")
            conc_list = nlp.get("concepts", {}).get("concepts", [])
            if conc_list:
                st.dataframe(pd.DataFrame(conc_list), use_container_width=True)
            else:
                st.info("No concepts tagged.")

        # Tab 5: Semantic Triples
        with tabs[4]:
            st.markdown("##### Semantic Knowledge Triples (Subject — Relation — Object)")
            rels = nlp.get("semantic", {}).get("relationships", [])
            if rels:
                st.dataframe(pd.DataFrame(rels), use_container_width=True)
            else:
                st.info("No explicit semantic triples identified.")

        # Tab 6: Keywords & Keyphrases
        with tabs[5]:
            col_k1, col_k2 = st.columns(2)
            with col_k1:
                st.markdown("##### Keyphrases (BGE Reranker v2 m3)")
                kps = nlp.get("bge_reranked_keyphrases") or nlp.get("keyphrases", {}).get("keyphrases", [])
                if kps:
                    st.dataframe(pd.DataFrame(kps), use_container_width=True)
                else:
                    st.info("No keyphrases found.")
            with col_k2:
                st.markdown("##### Salient Keywords (YAKE Engine)")
                kws = nlp.get("keywords", {}).get("keywords", [])
                if kws:
                    st.dataframe(pd.DataFrame(kws), use_container_width=True)
                else:
                    st.info("No keywords found.")

        # Tab 7: Executive Dossier
        with tabs[6]:
            st.markdown("##### Executive Intelligence Dossier")
            dossier_html = generate_executive_dossier_html(
                doc_id=m1.get("id", "article"),
                title=m1.get("title", "Government Document"),
                text=c_text,
                source=m1.get("source", "Web Ingestion"),
                language=m1.get("language", "en"),
                nlp=nlp,
            )
            import streamlit.components.v1 as components
            components.html(dossier_html, height=520, scrolling=True)

        # Tab 8: Preprocessing & Tokens
        with tabs[7]:
            st.markdown("##### Data Ingestion & Preprocessing Inspector")
            p_c1, p_c2 = st.columns(2)
            with p_c1:
                st.markdown("**Raw Web Scraped Content**")
                st.text_area("Raw Text Preview", m1.get("raw_text", full_json.get("Raw_Text", "")), height=220, disabled=True)
            with p_c2:
                st.markdown("**Cleaned & Normalized Text**")
                st.text_area("Cleaned Text Preview", c_text, height=220, disabled=True)

            st.markdown("##### Multilingual Token Stream")
            toks = m1.get("tokens", full_json.get("Tokens", []))
            if toks:
                tok_badges = " ".join([f'<span class="badge badge-neutral">{t}</span>' for t in toks[:60]])
                st.markdown(f'<div style="background:{BG_PANEL}; border:1px solid {BORDER_SUBTLE}; border-radius:6px; padding:12px; line-height:1.7;">{tok_badges}</div>', unsafe_allow_html=True)

        # Tab 9: Raw JSON Payload
        with tabs[8]:
            st.markdown("##### Complete Analytical JSON Representation")
            st.json(full_json)
