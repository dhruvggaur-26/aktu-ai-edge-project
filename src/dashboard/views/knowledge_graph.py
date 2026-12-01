"""
SentiEdge AI — Knowledge Graph & Relational Mapping View
Enterprise-grade multi-perspective semantic knowledge graph explorer.
"""

import html
import importlib
import pandas as pd
import streamlit as st
import src.knowledge.graph
importlib.reload(src.knowledge.graph)
from src.knowledge.graph import KnowledgeGraphService
from src.knowledge.db import KnowledgeBaseDB
from src.dashboard.theme import (
    BG_PANEL, BG_ELEVATED, BORDER_SUBTLE, TEXT_MAIN, TEXT_MUTED,
    ACCENT_PRIMARY, ACCENT_CYAN, STATUS_SUCCESS, STATUS_WARNING, get_svg_icon
)
from src.dashboard.components.graph_widget import render_enterprise_graph


def render_knowledge_graph_view(db: KnowledgeBaseDB):
    """Render the enterprise knowledge graph explorer with semantic triples, multi-perspective routing, and schema exports."""
    st.markdown(
        f"""
        <div style="margin-bottom: 20px;">
            <div style="display:flex; justify-content:space-between; align-items:flex-start;">
                <div>
                    <div style="font-size: 1.45rem; font-weight: 700; color: {TEXT_MAIN}; letter-spacing: -0.02em;">
                        Knowledge Graph & Semantic Triples Network
                    </div>
                    <div style="font-size: 0.85rem; color: {TEXT_MUTED}; margin-top: 4px;">
                        Interactive topological visualization of entity relationships, multi-hop ego neighborhoods, and evidentiary relational clauses.
                    </div>
                </div>
                <div style="display:flex; gap:8px;">
                    <span class="meta-pill" style="border-color: rgba(79, 140, 255, 0.4); color: {ACCENT_PRIMARY};">
                        {get_svg_icon("network", 13, ACCENT_PRIMARY)} Topology Solver Active
                    </span>
                    <span class="meta-pill" style="border-color: rgba(56, 198, 217, 0.4); color: {ACCENT_CYAN};">
                        {get_svg_icon("shield", 13, ACCENT_CYAN)} Real Database Triples
                    </span>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    graph_service = KnowledgeGraphService(db)

    # 1. High-Level Topology Metric Cards
    topo_metrics = graph_service.get_graph_topology_metrics()
    total_kb_rels = topo_metrics.get("total_relationships", 0)
    unique_rel_types = topo_metrics.get("unique_relation_types", 0)
    top_hubs = topo_metrics.get("top_source_hubs", [])
    top_hub_name = top_hubs[0]["name"] if top_hubs else "None"
    top_hub_cnt = top_hubs[0]["count"] if top_hubs else 0

    with db.get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(DISTINCT entity_text) FROM entities")
        total_unique_ents = cursor.fetchone()[0]

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.metric("Total Relational Triples", f"{total_kb_rels:,}", delta=f"{unique_rel_types} Distinct Predicates")
    with m2:
        st.metric("Total Mined Entities", f"{total_unique_ents:,}", delta="Multilingual Corpus")
    with m3:
        st.metric("Predicate Types", f"{unique_rel_types}", delta="Semantic Directed Edges")
    with m4:
        st.metric("Primary Network Hub", top_hub_name[:18] + ("..." if len(top_hub_name) > 18 else ""), delta=f"{top_hub_cnt} Outgoing Relations")

    st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)

    # 2. Multi-Perspective Navigation Tabs
    g_tab1, g_tab2, g_tab3, g_tab4, g_tab5 = st.tabs([
        "Interactive Graph Canvas",
        "Semantic Triples Ledger",
        "Top Hub Entities & Centrality",
        "Neo4j Cypher Schema",
        "W3C RDF Turtle Schema",
    ])

    with g_tab1:
        # Mode selector radio buttons
        mode_col, filter_col = st.columns([1, 2.5])
        with mode_col:
            graph_mode = st.radio(
                "Graph Perspective Mode",
                [
                    "Global Semantic Triples Network",
                    "Entity 2-Hop Ego Network",
                    "Document Knowledge Subgraph",
                    "Policy Concept Bipartite Graph",
                ],
                index=0,
                help="Switch between macro global triples, entity ego-centric neighborhoods, local document stars, or policy concept maps."
            )

        with filter_col:
            if graph_mode == "Global Semantic Triples Network":
                with db.get_connection() as conn:
                    cursor = conn.cursor()
                    cursor.execute("SELECT DISTINCT relation FROM relationships WHERE relation IS NOT NULL AND relation != '' ORDER BY relation")
                    all_rels = ["All Relationships"] + [r[0] for r in cursor.fetchall()]

                c1, c2, c3 = st.columns([1.5, 1.5, 1])
                with c1:
                    sel_rel = st.selectbox("Relationship Type", all_rels, index=0)
                with c2:
                    ent_query = st.text_input("Filter by Entity Text", placeholder="e.g. Narendra Modi, Maharashtra, Ministry...")
                with c3:
                    limit_nodes = st.slider("Node Threshold", 20, 200, 80, step=10)

                subgraph = graph_service.get_relationship_subgraph(
                    relation_type=sel_rel if sel_rel != "All Relationships" else None,
                    entity_filter=ent_query if ent_query.strip() else None,
                    limit=limit_nodes,
                )

            elif graph_mode == "Entity 2-Hop Ego Network":
                # Find entities with highest degree in relationships
                with db.get_connection() as conn:
                    cursor = conn.cursor()
                    cursor.execute("""
                        SELECT subject as ent, COUNT(*) as cnt 
                        FROM relationships 
                        GROUP BY subject 
                        ORDER BY cnt DESC 
                        LIMIT 40
                    """)
                    top_candidates = [r[0] for r in cursor.fetchall() if r[0]]

                c1, c2, c3 = st.columns([1.5, 1, 1])
                with c1:
                    sel_ego = st.selectbox("Select Key Center Entity", top_candidates if top_candidates else ["शिवराज सिंह चौहान"], index=0)
                with c2:
                    ego_hops = st.selectbox("Neighborhood Hops", [1, 2], index=1, format_func=lambda h: f"{h}-Hop Relational Ring")
                with c3:
                    ego_limit = st.slider("Neighbor Threshold", 10, 80, 40, step=5)

                subgraph = graph_service.get_entity_ego_network(
                    entity_name=sel_ego,
                    max_hops=ego_hops,
                    limit=ego_limit,
                )

            elif graph_mode == "Document Knowledge Subgraph":
                # Fetch documents that have relationships
                with db.get_connection() as conn:
                    cursor = conn.cursor()
                    cursor.execute("""
                        SELECT d.id, d.title, d.source, d.language, COUNT(r.id) as rcnt
                        FROM documents d
                        JOIN relationships r ON d.id = r.doc_id
                        GROUP BY d.id
                        ORDER BY rcnt DESC
                        LIMIT 35
                    """)
                    doc_rows = cursor.fetchall()

                doc_options = {}
                for dr in doc_rows:
                    disp_str = f"[{str(dr[3]).upper()}] {dr[1][:55]} ({dr[4]} triples)"
                    doc_options[disp_str] = dr[0]

                if not doc_options:
                    # Fallback to any recent document
                    with db.get_connection() as conn:
                        cursor = conn.cursor()
                        cursor.execute("SELECT id, title, source, language FROM documents ORDER BY id DESC LIMIT 20")
                        for dr in cursor.fetchall():
                            disp_str = f"[{str(dr[3]).upper()}] {(dr[1] or dr[0])[:55]}"
                            doc_options[disp_str] = dr[0]

                sel_doc_label = st.selectbox("Select Published Document for Local Subgraph Analysis", list(doc_options.keys()), index=0)
                chosen_doc_id = doc_options[sel_doc_label]
                subgraph = graph_service.get_document_subgraph(chosen_doc_id)

            else:  # Policy Concept Bipartite Graph
                c1, c2 = st.columns(2)
                with c1:
                    n_concepts = st.slider("Top National Concepts", 2, 8, 4)
                with c2:
                    n_ents = st.slider("Associated Entity Connections", 10, 50, 24, step=2)

                subgraph = graph_service.get_concept_entity_graph(
                    top_n_concepts=n_concepts,
                    top_n_entities=n_ents,
                )

        # Network Status Header
        n_count = subgraph.get("total_nodes", len(subgraph.get("nodes", [])))
        e_count = subgraph.get("total_edges", len(subgraph.get("edges", [])))
        density = subgraph.get("density", 0.0)
        avg_deg = subgraph.get("avg_degree", 0.0)

        st.markdown(
            f"""
            <div style="display:flex; justify-content:space-between; align-items:center; margin:10px 0 14px 0; font-size:0.82rem; color:{TEXT_MUTED}; background:{BG_PANEL}; border:1px solid {BORDER_SUBTLE}; border-radius:6px; padding:9px 14px;">
                <div style="display:flex; gap:16px; align-items:center;">
                    <span>Active Subgraph: <strong style="color:{TEXT_MAIN};">{n_count}</strong> entities</span>
                    <span style="color:{BORDER_SUBTLE};">|</span>
                    <span>Directed Relations: <strong style="color:{ACCENT_PRIMARY};">{e_count}</strong></span>
                    <span style="color:{BORDER_SUBTLE};">|</span>
                    <span>Graph Density: <strong style="color:{ACCENT_CYAN};">{density:.4f}</strong></span>
                    <span style="color:{BORDER_SUBTLE};">|</span>
                    <span>Avg Degree: <strong style="color:{STATUS_SUCCESS};">{avg_deg}</strong></span>
                </div>
                <div style="font-size:0.76rem; color:{TEXT_MUTED};">
                    Click any node or edge to open the Deep Inspector side drawer.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Render Enterprise Canvas
        render_enterprise_graph(subgraph["nodes"], subgraph["edges"], height=640)

        # Quick Reference Guide Below Graph
        st.markdown(
            f"""
            <div style="display:grid; grid-template-columns:repeat(auto-fit, minmax(260px, 1fr)); gap:12px; margin-top:16px;">
                <div style="background:{BG_PANEL}; border:1px solid {BORDER_SUBTLE}; border-radius:6px; padding:12px 14px; font-size:0.79rem;">
                    <div style="font-weight:600; color:{TEXT_MAIN}; margin-bottom:4px; display:flex; align-items:center; gap:6px;">
                        {get_svg_icon("compass", 14, ACCENT_PRIMARY)} Canvas Navigation & Zoom
                    </div>
                    <div style="color:{TEXT_MUTED}; line-height:1.45;">
                        Use mouse wheel or trackpad pinch to zoom. Click and drag empty space to pan. Click <strong>Fit View</strong> in the toolbar to center the network.
                    </div>
                </div>
                <div style="background:{BG_PANEL}; border:1px solid {BORDER_SUBTLE}; border-radius:6px; padding:12px 14px; font-size:0.79rem;">
                    <div style="font-weight:600; color:{TEXT_MAIN}; margin-bottom:4px; display:flex; align-items:center; gap:6px;">
                        {get_svg_icon("search", 14, ACCENT_CYAN)} In-Canvas Entity Locator
                    </div>
                    <div style="color:{TEXT_MUTED}; line-height:1.45;">
                        Type any entity name in the top canvas search input to immediately smooth-pan and highlight the node with degree metrics.
                    </div>
                </div>
                <div style="background:{BG_PANEL}; border:1px solid {BORDER_SUBTLE}; border-radius:6px; padding:12px 14px; font-size:0.79rem;">
                    <div style="font-weight:600; color:{TEXT_MAIN}; margin-bottom:4px; display:flex; align-items:center; gap:6px;">
                        {get_svg_icon("layers", 14, STATUS_SUCCESS)} Physics Solver Selection
                    </div>
                    <div style="color:{TEXT_MUTED}; line-height:1.45;">
                        Switch between <strong>ForceAtlas2</strong> (organic clustering), <strong>Barnes-Hut</strong> (gravity repelling), and <strong>Hierarchical</strong> (top-down DAG).
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with g_tab2:
        st.markdown(
            f"""
            <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:12px;">
                <div style="font-size:0.95rem; font-weight:600; color:{TEXT_MAIN};">
                    Mined Semantic Triples Ledger & Evidentiary Clauses
                </div>
                <div style="font-size:0.8rem; color:{TEXT_MUTED};">
                    Subject — Predicate — Object Triples with Source Context
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        with db.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT r.id, r.doc_id, r.subject, r.relation, r.object, r.evidence, d.title, d.source, d.language
                FROM relationships r
                JOIN documents d ON r.doc_id = d.id
                ORDER BY r.id ASC
                LIMIT 250
            """)
            triples = cursor.fetchall()

        if triples:
            rows_html = []
            for t in triples:
                tid = t[0]
                doc_id = t[1]
                subj = html.escape(str(t[2]))
                rel = html.escape(str(t[3]))
                obj = html.escape(str(t[4]))
                ev = html.escape(str(t[5] or "Evidentiary context mined via Dependency Parsing & OpenIE."))
                doc_title = html.escape(str(t[6] or "Government Press Release"))
                source = html.escape(str(t[7] or "Government Portal"))
                lang = html.escape(str(t[8] or "en").upper())

                rows_html.append(f"""
                <tr style="border-bottom: 1px solid {BORDER_SUBTLE};">
                    <td style="padding:10px 12px; font-weight:600; color:{TEXT_MAIN}; white-space:nowrap;">{subj}</td>
                    <td style="padding:10px 12px; white-space:nowrap;">
                        <span style="display:inline-block; padding:2px 8px; border-radius:4px; font-size:0.75rem; font-weight:600; background:rgba(79, 140, 255, 0.15); color:{ACCENT_PRIMARY}; border:1px solid rgba(79, 140, 255, 0.3);">
                            {rel}
                        </span>
                    </td>
                    <td style="padding:10px 12px; font-weight:600; color:{TEXT_MAIN}; white-space:nowrap;">{obj}</td>
                    <td style="padding:10px 12px; color:{TEXT_MUTED}; font-size:0.82rem; line-height:1.4; max-width:420px;">
                        <div style="font-style:italic; border-left:2px solid {ACCENT_CYAN}; padding-left:8px; margin-bottom:4px; color:#CAD5E8;">
                            "{ev}"
                        </div>
                        <div style="font-size:0.74rem; color:{TEXT_MUTED};">
                            Doc: <span style="color:{ACCENT_PRIMARY};">{doc_title[:45]}...</span> &bull; {source} &bull; <span class="meta-pill" style="padding:1px 5px; font-size:0.7rem;">{lang}</span>
                        </div>
                    </td>
                </tr>
                """)

            st.markdown(
                f"""
                <div style="background:{BG_PANEL}; border:1px solid {BORDER_SUBTLE}; border-radius:8px; overflow-x:auto; max-height:560px; overflow-y:auto;">
                    <table style="width:100%; border-collapse:collapse; font-size:0.84rem; text-align:left;">
                        <thead>
                            <tr style="background:#091424; border-bottom:1px solid {BORDER_SUBTLE}; color:{TEXT_MUTED}; font-size:0.76rem; text-transform:uppercase; letter-spacing:0.04em;">
                                <th style="padding:10px 12px;">Subject Entity</th>
                                <th style="padding:10px 12px;">Directed Predicate</th>
                                <th style="padding:10px 12px;">Object Entity</th>
                                <th style="padding:10px 12px;">Mined Evidentiary Clause & Provenance</th>
                            </tr>
                        </thead>
                        <tbody>
                            {"".join(rows_html)}
                        </tbody>
                    </table>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.info("No semantic triples recorded in database.")

    with g_tab3:
        st.markdown(
            f"""
            <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:12px;">
                <div style="font-size:0.95rem; font-weight:600; color:{TEXT_MAIN};">
                    Top Hub Entities & Network Centrality
                </div>
                <div style="font-size:0.8rem; color:{TEXT_MUTED};">
                    Entities with the highest directed connectivity across government publications
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        with db.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT e.entity_text, e.entity_label,
                       COUNT(DISTINCT r1.id) as out_degree,
                       COUNT(DISTINCT r2.id) as in_degree,
                       COUNT(DISTINCT e.doc_id) as doc_count
                FROM entities e
                LEFT JOIN relationships r1 ON e.entity_text = r1.subject
                LEFT JOIN relationships r2 ON e.entity_text = r2.object
                WHERE (r1.id IS NOT NULL OR r2.id IS NOT NULL)
                GROUP BY e.entity_text, e.entity_label
                ORDER BY (out_degree + in_degree) DESC
                LIMIT 50
            """)
            hub_rows = cursor.fetchall()

        if hub_rows:
            max_deg = max((r[2] + r[3]) for r in hub_rows) if hub_rows else 1
            h_html = []
            for hr in hub_rows:
                ent_name = html.escape(str(hr[0]))
                ent_cat = html.escape(str(hr[1] or "ENTITY")).upper()
                out_deg = hr[2]
                in_deg = hr[3]
                tot_deg = out_deg + in_deg
                doc_cnt = hr[4]
                pct = int((tot_deg / max(1, max_deg)) * 100)

                cat_color = {
                    "PERSON": "#38C6D9",
                    "ORGANIZATION": "#A78BFA",
                    "LOCATION": "#34D399",
                    "GPE": "#34D399",
                    "DATE": "#FBBF24",
                }.get(ent_cat, "#94A8C4")

                h_html.append(f"""
                <tr style="border-bottom: 1px solid {BORDER_SUBTLE};">
                    <td style="padding:10px 12px; font-weight:600; color:{TEXT_MAIN};">{ent_name}</td>
                    <td style="padding:10px 12px;">
                        <span style="display:inline-block; padding:2px 8px; border-radius:4px; font-size:0.73rem; font-weight:600; background:rgba(255,255,255,0.06); color:{cat_color}; border:1px solid {cat_color}40;">
                            {ent_cat}
                        </span>
                    </td>
                    <td style="padding:10px 12px; font-weight:700; color:{ACCENT_PRIMARY};">{tot_deg}</td>
                    <td style="padding:10px 12px; color:{TEXT_MUTED};">{out_deg}</td>
                    <td style="padding:10px 12px; color:{TEXT_MUTED};">{in_deg}</td>
                    <td style="padding:10px 12px; color:{TEXT_MUTED};">{doc_cnt}</td>
                    <td style="padding:10px 12px; width:180px;">
                        <div style="background:#091424; border-radius:4px; height:8px; overflow:hidden; border:1px solid {BORDER_SUBTLE};">
                            <div style="background:linear-gradient(90deg, {ACCENT_PRIMARY}, {ACCENT_CYAN}); height:100%; width:{pct}%;"></div>
                        </div>
                    </td>
                </tr>
                """)

            st.markdown(
                f"""
                <div style="background:{BG_PANEL}; border:1px solid {BORDER_SUBTLE}; border-radius:8px; overflow-x:auto; max-height:560px; overflow-y:auto;">
                    <table style="width:100%; border-collapse:collapse; font-size:0.84rem; text-align:left;">
                        <thead>
                            <tr style="background:#091424; border-bottom:1px solid {BORDER_SUBTLE}; color:{TEXT_MUTED}; font-size:0.76rem; text-transform:uppercase; letter-spacing:0.04em;">
                                <th style="padding:10px 12px;">Entity Name</th>
                                <th style="padding:10px 12px;">Semantic Category</th>
                                <th style="padding:10px 12px;">Total Degree</th>
                                <th style="padding:10px 12px;">Out-Degree</th>
                                <th style="padding:10px 12px;">In-Degree</th>
                                <th style="padding:10px 12px;">Docs Mentioned</th>
                                <th style="padding:10px 12px;">Relative Centrality</th>
                            </tr>
                        </thead>
                        <tbody>
                            {"".join(h_html)}
                        </tbody>
                    </table>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.info("No hub entities found.")

    with g_tab4:
        st.markdown(
            f"""
            <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:12px;">
                <div style="font-size:0.95rem; font-weight:600; color:{TEXT_MAIN};">
                    Neo4j Cypher Graph Database Script
                </div>
                <div style="font-size:0.8rem; color:{TEXT_MUTED};">
                    Directly executable Cypher statements for graph ingestion
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        cypher_code = graph_service.export_neo4j_cypher(limit=75)
        st.code(cypher_code, language="cypher")

    with g_tab5:
        st.markdown(
            f"""
            <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:12px;">
                <div style="font-size:0.95rem; font-weight:600; color:{TEXT_MAIN};">
                    W3C RDF Turtle Semantic Web Representation
                </div>
                <div style="font-size:0.8rem; color:{TEXT_MUTED};">
                    FOAF, Dublin Core, and Schema.org interoperable Linked Data
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        rdf_code = graph_service.export_rdf_turtle(limit=75)
        st.code(rdf_code, language="turtle")
