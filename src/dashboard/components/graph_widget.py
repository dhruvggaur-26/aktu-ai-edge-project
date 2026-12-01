"""
SentiEdge AI — Enterprise Interactive Knowledge Graph Component
High-performance dark navy topological graph engine with multi-layout physics,
interactive node/edge inspection side drawer, instant search, and real-time filtering.
"""

import json
from typing import Any, Dict, List, Optional
import streamlit as st
import streamlit.components.v1 as components
from src.dashboard.theme import (
    BG_MAIN, BG_PANEL, BG_ELEVATED, BORDER_SUBTLE, 
    TEXT_MAIN, TEXT_MUTED, ACCENT_PRIMARY, ACCENT_CYAN,
    STATUS_SUCCESS, STATUS_WARNING, STATUS_DANGER
)


def render_enterprise_graph(
    nodes: List[Dict[str, Any]],
    edges: List[Dict[str, Any]],
    height: int = 650,
    container_id: str = "sentiedge_graph_canvas",
):
    """
    Render an enterprise dark navy-themed interactive Vis.js graph with smooth physics,
    arrowheads, click inspection side drawer, zoom controls, and instant node search.
    """
    if not nodes:
        st.info("No relational graph nodes available matching the selected criteria.")
        return

    # Category counts for legend
    cat_counts = {"DOCUMENT": 0, "PERSON": 0, "ORGANIZATION": 0, "LOCATION": 0, "CONCEPT": 0, "OTHER": 0}

    # Theme-aligned node styling
    styled_nodes = []
    for n in nodes:
        n_type = str(n.get("type", "entity")).lower()
        raw_cat = str(n.get("category", "")).upper()

        if n_type == "document" or "DOC" in raw_cat:
            cat = "DOCUMENT"
            bg = "#1E3A8A"
            border = "#60A5FA"
            shape = "box"
            size = n.get("size", 24)
        elif n_type == "concept" or "CONCEPT" in raw_cat:
            cat = "CONCEPT"
            bg = "#854D0E"
            border = "#F59E0B"
            shape = "diamond"
            size = n.get("size", 20)
        else:
            if "PER" in raw_cat:
                cat = "PERSON"
                bg = "#0369A1"
                border = "#38BDF8"
            elif "ORG" in raw_cat:
                cat = "ORGANIZATION"
                bg = "#6D28D9"
                border = "#A78BFA"
            elif "LOC" in raw_cat:
                cat = "LOCATION"
                bg = "#047857"
                border = "#34D399"
            else:
                cat = "OTHER"
                bg = "#1E293B"
                border = ACCENT_CYAN
            shape = "dot"
            size = n.get("size", 16)

        cat_counts[cat] = cat_counts.get(cat, 0) + 1

        styled_nodes.append({
            "id": n["id"],
            "label": str(n.get("label", n["id"]))[:35],
            "title": f"<b>{n.get('label', n['id'])}</b><br>Category: {cat}<br>Degree: {n.get('degree', 1)}",
            "shape": shape,
            "size": size,
            "category": cat,
            "degree": n.get("degree", 1),
            "in_degree": n.get("in_degree", 0),
            "out_degree": n.get("out_degree", 0),
            "incoming_relations": n.get("incoming_relations", []),
            "outgoing_relations": n.get("outgoing_relations", []),
            "associated_docs": n.get("associated_docs", []),
            "concepts": n.get("concepts", []),
            "color": {
                "background": bg,
                "border": border,
                "highlight": {
                    "background": ACCENT_PRIMARY,
                    "border": "#FFFFFF",
                },
                "hover": {
                    "background": border,
                    "border": "#FFFFFF",
                },
            },
            "font": {
                "color": TEXT_MAIN,
                "size": 12,
                "face": "Inter, sans-serif",
                "strokeWidth": 2,
                "strokeColor": BG_MAIN,
            },
            "borderWidth": 2.0 if n.get("is_ego") else 1.5,
            "shadow": bool(n.get("is_ego")),
        })

    styled_edges = []
    for e in edges:
        lbl = str(e.get("label", ""))
        styled_edges.append({
            "id": e.get("id"),
            "from": e.get("source") or e.get("from"),
            "to": e.get("target") or e.get("to"),
            "label": lbl,
            "evidence": e.get("evidence", ""),
            "doc_id": e.get("doc_id", ""),
            "doc_title": e.get("doc_title", ""),
            "doc_source": e.get("doc_source", ""),
            "language": e.get("language", "EN"),
            "doc_url": e.get("doc_url", ""),
            "arrows": {
                "to": {
                    "enabled": True,
                    "scaleFactor": 0.75,
                    "type": "arrow",
                }
            },
            "color": {
                "color": BORDER_SUBTLE,
                "highlight": ACCENT_CYAN,
                "hover": ACCENT_PRIMARY,
            },
            "font": {
                "color": TEXT_MUTED,
                "size": 10,
                "face": "Inter, sans-serif",
                "strokeWidth": 2,
                "strokeColor": BG_MAIN,
                "align": "horizontal",
            },
            "smooth": {"type": "continuous", "roundness": 0.15},
            "hoverWidth": 2.5,
            "selectionWidth": 3.0,
        })

    nodes_json = json.dumps(styled_nodes, ensure_ascii=False).replace("</script>", "<\\/script>")
    edges_json = json.dumps(styled_edges, ensure_ascii=False).replace("</script>", "<\\/script>")

    html_code = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <meta charset="utf-8">
        <script type="text/javascript" src="https://cdnjs.cloudflare.com/ajax/libs/vis-network/9.1.9/standalone/umd/vis-network.min.js" onerror="this.onerror=null;this.src='https://unpkg.com/vis-network/standalone/umd/vis-network.min.js';"></script>
        <style>
            * {{
                box-sizing: border-box;
            }}
            body {{
                margin: 0;
                padding: 0;
                background-color: {BG_MAIN};
                color: {TEXT_MAIN};
                font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
                overflow: hidden;
            }}
            #graph-wrapper {{
                position: relative;
                width: 100%;
                height: {height}px;
                background-color: {BG_MAIN};
                border: 1px solid {BORDER_SUBTLE};
                border-radius: 8px;
                overflow: hidden;
            }}
            #{container_id} {{
                width: 100%;
                height: 100%;
            }}
            
            /* Top in-canvas toolbar */
            .graph-toolbar {{
                position: absolute;
                top: 12px;
                left: 12px;
                right: 12px;
                z-index: 100;
                display: flex;
                align-items: center;
                justify-content: space-between;
                gap: 8px;
                pointer-events: none;
            }}
            .toolbar-left, .toolbar-right {{
                display: flex;
                align-items: center;
                gap: 6px;
                pointer-events: auto;
            }}
            .toolbar-card {{
                background: {BG_PANEL}E6;
                border: 1px solid {BORDER_SUBTLE};
                padding: 5px 8px;
                border-radius: 6px;
                display: flex;
                align-items: center;
                gap: 6px;
                backdrop-filter: blur(8px);
                box-shadow: 0 4px 12px rgba(0,0,0,0.3);
            }}
            .toolbar-btn {{
                background: {BG_ELEVATED};
                color: {TEXT_MAIN};
                border: 1px solid {BORDER_SUBTLE};
                padding: 6px 11px;
                font-size: 11px;
                font-weight: 600;
                border-radius: 4px;
                cursor: pointer;
                transition: all 0.15s ease;
                display: inline-flex;
                align-items: center;
                gap: 4px;
            }}
            .toolbar-btn:hover {{
                background: {ACCENT_PRIMARY};
                color: #FFFFFF;
                border-color: {ACCENT_PRIMARY};
            }}
            .toolbar-btn.active {{
                background: {ACCENT_PRIMARY}30;
                color: {ACCENT_PRIMARY};
                border-color: {ACCENT_PRIMARY};
            }}
            .toolbar-select, .toolbar-input {{
                background: {BG_ELEVATED};
                color: {TEXT_MAIN};
                border: 1px solid {BORDER_SUBTLE};
                padding: 5px 10px;
                font-size: 11px;
                border-radius: 4px;
                outline: none;
            }}
            .toolbar-input:focus, .toolbar-select:focus {{
                border-color: {ACCENT_PRIMARY};
            }}
            .toolbar-input {{
                width: 180px;
            }}

            /* Legend */
            .graph-legend {{
                position: absolute;
                bottom: 12px;
                left: 12px;
                z-index: 100;
                background: {BG_PANEL}E6;
                border: 1px solid {BORDER_SUBTLE};
                padding: 7px 12px;
                border-radius: 6px;
                font-size: 11px;
                display: flex;
                gap: 12px;
                color: {TEXT_MUTED};
                backdrop-filter: blur(8px);
                pointer-events: auto;
            }}
            .legend-item {{
                display: flex;
                align-items: center;
                gap: 6px;
                cursor: pointer;
                user-select: none;
            }}
            .legend-item:hover {{
                color: {TEXT_MAIN};
            }}
            .legend-dot {{
                width: 9px;
                height: 9px;
                border-radius: 50%;
                display: inline-block;
            }}

            /* Sliding side inspector panel */
            #side-inspector {{
                position: absolute;
                top: 0;
                right: 0;
                width: 380px;
                height: 100%;
                background: {BG_PANEL}F7;
                border-left: 1px solid {BORDER_SUBTLE};
                z-index: 105;
                backdrop-filter: blur(12px);
                display: flex;
                flex-direction: column;
                transform: translateX(100%);
                transition: transform 0.25s cubic-bezier(0.16, 1, 0.3, 1);
                box-shadow: -4px 0 24px rgba(0,0,0,0.5);
            }}
            #side-inspector.open {{
                transform: translateX(0);
            }}
            .inspector-header {{
                padding: 14px 16px;
                border-bottom: 1px solid {BORDER_SUBTLE};
                display: flex;
                align-items: flex-start;
                justify-content: space-between;
                gap: 10px;
            }}
            .inspector-title {{
                font-size: 14px;
                font-weight: 700;
                color: {TEXT_MAIN};
                letter-spacing: -0.01em;
                word-break: break-word;
            }}
            .close-inspector-btn {{
                background: transparent;
                border: none;
                color: {TEXT_MUTED};
                font-size: 18px;
                font-weight: bold;
                cursor: pointer;
                line-height: 1;
                padding: 2px 6px;
                border-radius: 4px;
            }}
            .close-inspector-btn:hover {{
                color: #FFFFFF;
                background: {BG_ELEVATED};
            }}
            .inspector-body {{
                padding: 14px 16px;
                overflow-y: auto;
                flex: 1;
                font-size: 12px;
                color: {TEXT_MUTED};
                line-height: 1.6;
            }}
            .inspector-body::-webkit-scrollbar {{
                width: 5px;
            }}
            .inspector-body::-webkit-scrollbar-track {{
                background: transparent;
            }}
            .inspector-body::-webkit-scrollbar-thumb {{
                background: {BORDER_SUBTLE};
                border-radius: 3px;
            }}
            
            /* Inspector widgets */
            .meta-grid {{
                display: grid;
                grid-template-columns: repeat(3, 1fr);
                gap: 8px;
                margin-bottom: 14px;
            }}
            .meta-box {{
                background: {BG_ELEVATED};
                border: 1px solid {BORDER_SUBTLE};
                border-radius: 6px;
                padding: 8px;
                text-align: center;
            }}
            .meta-box-label {{
                font-size: 10px;
                font-weight: 600;
                color: {TEXT_MUTED};
                text-transform: uppercase;
                letter-spacing: 0.05em;
            }}
            .meta-box-val {{
                font-size: 14px;
                font-weight: 700;
                color: {TEXT_MAIN};
                margin-top: 2px;
            }}
            .section-label {{
                font-size: 10px;
                font-weight: 700;
                color: #8CA0BA;
                text-transform: uppercase;
                letter-spacing: 0.07em;
                margin-top: 14px;
                margin-bottom: 8px;
                border-bottom: 1px solid {BORDER_SUBTLE};
                padding-bottom: 4px;
            }}
            .rel-card {{
                background: {BG_ELEVATED};
                border: 1px solid {BORDER_SUBTLE};
                border-radius: 5px;
                padding: 9px 11px;
                margin-bottom: 8px;
                font-size: 11.5px;
            }}
            .rel-header {{
                display: flex;
                align-items: center;
                justify-content: space-between;
                margin-bottom: 4px;
            }}
            .rel-evidence {{
                color: #CBD5E1;
                font-style: italic;
                font-size: 11px;
                margin-top: 4px;
                line-height: 1.45;
                border-left: 2px solid {ACCENT_PRIMARY};
                padding-left: 8px;
            }}
            .doc-card {{
                background: {BG_ELEVATED};
                border: 1px solid {BORDER_SUBTLE};
                border-radius: 5px;
                padding: 9px 11px;
                margin-bottom: 8px;
            }}
            .doc-card-title {{
                color: {TEXT_MAIN};
                font-weight: 600;
                font-size: 11.5px;
                margin-bottom: 4px;
            }}
            .tag-pill {{
                display: inline-block;
                padding: 2px 7px;
                border-radius: 3px;
                font-size: 10px;
                font-weight: 600;
                margin: 2px 3px 2px 0;
            }}
            .tag-cyan {{ background: {ACCENT_CYAN}20; color: {ACCENT_CYAN}; border: 1px solid {ACCENT_CYAN}40; }}
            .tag-primary {{ background: {ACCENT_PRIMARY}20; color: {ACCENT_PRIMARY}; border: 1px solid {ACCENT_PRIMARY}40; }}
            .tag-amber {{ background: #F59E0B20; color: #FBBF24; border: 1px solid #F59E0B40; }}
            .tag-green {{ background: #10B98120; color: #34D399; border: 1px solid #10B98140; }}
        </style>
    </head>
    <body>
        <div id="graph-wrapper">
            <!-- Top In-Canvas Toolbar -->
            <div class="graph-toolbar">
                <div class="toolbar-left">
                    <div class="toolbar-card">
                        <span style="font-size: 11px; font-weight: 600; color: {TEXT_MUTED}; text-transform: uppercase;">Solver:</span>
                        <select id="solver-select" class="toolbar-select" onchange="changeLayout(this.value)">
                            <option value="forceAtlas2Based">ForceAtlas2 (Clustered)</option>
                            <option value="barnesHut">Barnes-Hut (Repulsion)</option>
                            <option value="hierarchical">Hierarchical (DAG)</option>
                        </select>
                    </div>
                    <div class="toolbar-card">
                        <input id="node-search" class="toolbar-input" placeholder="Search node to focus..." list="node-list" onchange="focusNodeByName(this.value)" />
                        <datalist id="node-list"></datalist>
                    </div>
                </div>
                <div class="toolbar-right">
                    <div class="toolbar-card">
                        <button class="toolbar-btn" onclick="network.fit({{animation: true}})">Fit View</button>
                        <button class="toolbar-btn" id="physics-btn" onclick="togglePhysics()">Freeze</button>
                        <button class="toolbar-btn" onclick="resetZoom()">Reset</button>
                    </div>
                </div>
            </div>

            <!-- Side Inspector Drawer -->
            <div id="side-inspector">
                <div class="inspector-header">
                    <div>
                        <div id="ins-badge-container"></div>
                        <div class="inspector-title" id="ins-title">Entity Details</div>
                    </div>
                    <button class="close-inspector-btn" onclick="closeInspector()">×</button>
                </div>
                <div class="inspector-body" id="ins-body">
                    <p>Select any node or directed relationship on the canvas to inspect its semantic properties, supporting clauses, and document citations.</p>
                </div>
            </div>

            <!-- Bottom Left Legend -->
            <div class="graph-legend">
                <div class="legend-item" onclick="filterByCategory('DOCUMENT')">
                    <span class="legend-dot" style="background: #1E3A8A; border: 1px solid #60A5FA;"></span> Document ({cat_counts['DOCUMENT']})
                </div>
                <div class="legend-item" onclick="filterByCategory('PERSON')">
                    <span class="legend-dot" style="background: #0369A1; border: 1px solid #38BDF8;"></span> Person ({cat_counts['PERSON']})
                </div>
                <div class="legend-item" onclick="filterByCategory('ORGANIZATION')">
                    <span class="legend-dot" style="background: #6D28D9; border: 1px solid #A78BFA;"></span> Org ({cat_counts['ORGANIZATION']})
                </div>
                <div class="legend-item" onclick="filterByCategory('LOCATION')">
                    <span class="legend-dot" style="background: #047857; border: 1px solid #34D399;"></span> Location ({cat_counts['LOCATION']})
                </div>
                <div class="legend-item" onclick="filterByCategory('CONCEPT')">
                    <span class="legend-dot" style="background: #854D0E; border: 1px solid #F59E0B;"></span> Concept ({cat_counts['CONCEPT']})
                </div>
            </div>

            <div id="{container_id}"></div>
        </div>

        <script type="text/javascript">
            const rawNodes = {nodes_json};
            const rawEdges = {edges_json};

            let network = null;
            let nodesDataSet = null;
            let edgesDataSet = null;
            let physicsEnabled = true;

            function initGraph() {{
                if (typeof vis === 'undefined') {{
                    setTimeout(initGraph, 60);
                    return;
                }}

                const container = document.getElementById('{container_id}');
                if (!container) return;

                // Populate search autocomplete datalist
                const datalist = document.getElementById('node-list');
                if (datalist && datalist.children.length === 0) {{
                    rawNodes.forEach(n => {{
                        const opt = document.createElement('option');
                        opt.value = n.id;
                        datalist.appendChild(opt);
                    }});
                }}

                nodesDataSet = new vis.DataSet(rawNodes);
                edgesDataSet = new vis.DataSet(rawEdges);

                const data = {{
                    nodes: nodesDataSet,
                    edges: edgesDataSet
                }};

                const baseOptions = {{
                    nodes: {{
                        borderWidth: 1.5,
                        font: {{ color: '{TEXT_MAIN}' }}
                    }},
                    edges: {{
                        arrows: {{ to: {{ enabled: true, scaleFactor: 0.75 }} }},
                        color: {{ color: '{BORDER_SUBTLE}' }}
                    }},
                    physics: {{
                        enabled: true,
                        solver: 'forceAtlas2Based',
                        forceAtlas2Based: {{
                            gravitationalConstant: -38,
                            centralGravity: 0.007,
                            springLength: 90,
                            springConstant: 0.08,
                            damping: 0.65
                        }},
                        stabilization: {{ iterations: 140 }}
                    }},
                    interaction: {{
                        hover: true,
                        tooltipDelay: 120,
                        zoomView: true,
                        dragView: true,
                        dragNodes: true,
                        multiselect: false
                    }}
                }};

                network = new vis.Network(container, data, baseOptions);

                network.on('click', function(params) {{
                    if (params.nodes.length > 0) {{
                        const nodeId = params.nodes[0];
                        const node = rawNodes.find(n => n.id === nodeId);
                        if (node) inspectNode(node);
                    }} else if (params.edges.length > 0) {{
                        const edgeId = params.edges[0];
                        const edge = rawEdges.find(e => e.id === edgeId || (e.from === params.edges[0].from && e.to === params.edges[0].to));
                        if (edge) inspectEdge(edge);
                    }} else {{
                        closeInspector();
                    }}
                }});
            }}

            if (document.readyState === 'loading') {{
                document.addEventListener('DOMContentLoaded', initGraph);
            }} else {{
                initGraph();
            }}

            function togglePhysics() {{
                if (!network) return;
                physicsEnabled = !physicsEnabled;
                network.setOptions({{ physics: {{ enabled: physicsEnabled }} }});
                const btn = document.getElementById('physics-btn');
                if (btn) {{
                    btn.innerText = physicsEnabled ? 'Freeze' : 'Unfreeze';
                    btn.classList.toggle('active', !physicsEnabled);
                }}
            }}

            function resetZoom() {{
                if (!network) return;
                network.moveTo({{ scale: 1.0, animation: true }});
            }}

            function changeLayout(solver) {{
                if (!network) return;
                if (solver === 'hierarchical') {{
                    network.setOptions({{
                        layout: {{
                            hierarchical: {{
                                enabled: true,
                                direction: 'LR',
                                sortMethod: 'directed',
                                nodeSpacing: 160,
                                levelSeparation: 180
                            }}
                        }},
                        physics: {{ enabled: false }}
                    }});
                }} else {{
                    network.setOptions({{
                        layout: {{ hierarchical: {{ enabled: false }} }},
                        physics: {{
                            enabled: physicsEnabled,
                            solver: solver,
                            barnesHut: {{ gravitationalConstant: -3000, centralGravity: 0.3, springLength: 95 }},
                            forceAtlas2Based: {{ gravitationalConstant: -38, centralGravity: 0.007, springLength: 90 }}
                        }}
                    }});
                }}
            }}

            function focusNodeByName(name) {{
                if (!name || !network) return;
                const match = rawNodes.find(n => n.id.toLowerCase() === name.toLowerCase() || (n.label && n.label.toLowerCase() === name.toLowerCase()));
                if (match) {{
                    network.selectNodes([match.id]);
                    network.focus(match.id, {{
                        scale: 1.4,
                        animation: {{ duration: 500, easingFunction: 'easeInOutQuad' }}
                    }});
                    inspectNode(match);
                }}
            }}

            function filterByCategory(category) {{
                if (!network || !nodesDataSet || !edgesDataSet) return;
                nodesDataSet.clear();
                edgesDataSet.clear();
                if (category === 'ALL') {{
                    nodesDataSet.add(rawNodes);
                    edgesDataSet.add(rawEdges);
                }} else {{
                    const filteredNodes = rawNodes.filter(n => n.category === category);
                    const nodeIds = new Set(filteredNodes.map(n => n.id));
                    const filteredEdges = rawEdges.filter(e => nodeIds.has(e.from) && nodeIds.has(e.to));
                    nodesDataSet.add(filteredNodes);
                    edgesDataSet.add(filteredEdges);
                }}
                network.fit({{ animation: true }});
            }}

            function closeInspector() {{
                document.getElementById('side-inspector').classList.remove('open');
                // Restore node highlights
                network.unselectAll();
            }}

            function inspectNode(node) {{
                const side = document.getElementById('side-inspector');
                const title = document.getElementById('ins-title');
                const badge = document.getElementById('ins-badge-container');
                const body = document.getElementById('ins-body');

                title.innerText = node.label || node.id;
                
                let badgeClass = 'tag-primary';
                if (node.category === 'PERSON') badgeClass = 'tag-cyan';
                else if (node.category === 'ORGANIZATION') badgeClass = 'tag-primary';
                else if (node.category === 'LOCATION') badgeClass = 'tag-green';
                else if (node.category === 'CONCEPT') badgeClass = 'tag-amber';

                badge.innerHTML = `<span class="tag-pill ${{badgeClass}}">${{node.category || 'ENTITY'}}</span>`;

                let html = `
                    <div class="meta-grid">
                        <div class="meta-box"><div class="meta-box-label">Total Degree</div><div class="meta-box-val">${{node.degree || 1}}</div></div>
                        <div class="meta-box"><div class="meta-box-label">In-Degree</div><div class="meta-box-val">${{node.in_degree || 0}}</div></div>
                        <div class="meta-box"><div class="meta-box-label">Out-Degree</div><div class="meta-box-val">${{node.out_degree || 0}}</div></div>
                    </div>
                `;

                // Outgoing relations
                const outRels = node.outgoing_relations || [];
                const inRels = node.incoming_relations || [];

                if (outRels.length > 0 || inRels.length > 0) {{
                    html += `<div class="section-label">Directed Knowledge Triples</div>`;
                    outRels.forEach(r => {{
                        html += `
                            <div class="rel-card">
                                <div class="rel-header">
                                    <span style="font-weight:600; color:{TEXT_MAIN};">→ [${{r.relation}}]</span>
                                    <span style="color:{ACCENT_CYAN}; font-weight:600;">${{r.target}}</span>
                                </div>
                                ${{r.evidence ? `<div class="rel-evidence">"${{r.evidence}}"</div>` : ''}}
                            </div>
                        `;
                    }});
                    inRels.forEach(r => {{
                        html += `
                            <div class="rel-card">
                                <div class="rel-header">
                                    <span style="color:{ACCENT_CYAN}; font-weight:600;">${{r.source}}</span>
                                    <span style="font-weight:600; color:{TEXT_MAIN};">→ [${{r.relation}}]</span>
                                </div>
                                ${{r.evidence ? `<div class="rel-evidence">"${{r.evidence}}"</div>` : ''}}
                            </div>
                        `;
                    }});
                }}

                // Associated Documents
                const docs = node.associated_docs || [];
                if (docs.length > 0) {{
                    html += `<div class="section-label">Mined Source Documents (${{docs.length}})</div>`;
                    docs.forEach(d => {{
                        html += `
                            <div class="doc-card">
                                <div class="doc-card-title">${{d.title}}</div>
                                <div style="font-size:10.5px; color:{TEXT_MUTED}; display:flex; justify-content:space-between;">
                                    <span>${{d.source}} · ${{d.language}}</span>
                                    <span style="color:{ACCENT_PRIMARY}; font-weight:600;">${{d.id}}</span>
                                </div>
                            </div>
                        `;
                    }});
                }}

                // Policy Concepts
                const concepts = node.concepts || [];
                if (concepts.length > 0) {{
                    html += `<div class="section-label">Associated Policy Concepts</div><div>`;
                    concepts.forEach(c => {{
                        html += `<span class="tag-pill tag-amber">${{c.concept}} (${{c.score || ''}})</span>`;
                    }});
                    html += `</div>`;
                }}

                body.innerHTML = html;
                side.classList.add('open');
            }}

            function inspectEdge(edge) {{
                const side = document.getElementById('side-inspector');
                const title = document.getElementById('ins-title');
                const badge = document.getElementById('ins-badge-container');
                const body = document.getElementById('ins-body');

                title.innerText = `[${{edge.label || 'RELATION'}}]`;
                badge.innerHTML = `<span class="tag-pill tag-cyan">RELATIONAL TRIPLE</span>`;

                let html = `
                    <div class="rel-card" style="margin-top: 10px;">
                        <div style="font-size: 11px; color: {TEXT_MUTED}; text-transform: uppercase; font-weight: 600;">Triple Flow</div>
                        <div style="margin: 6px 0; font-size: 13px; font-weight: 700; color: {TEXT_MAIN};">
                            <span style="color: {ACCENT_CYAN};">${{edge.from}}</span> 
                            <span style="color: {ACCENT_PRIMARY}; margin: 0 4px;">—[${{edge.label}}]—></span> 
                            <span style="color: {ACCENT_CYAN};">${{edge.to}}</span>
                        </div>
                    </div>
                `;

                if (edge.evidence) {{
                    html += `
                        <div class="section-label">Mined Evidentiary Clause</div>
                        <div class="rel-card" style="border-left: 3px solid {ACCENT_PRIMARY};">
                            <div style="font-style: italic; color: #E2E8F0; line-height: 1.55;">"${{edge.evidence}}"</div>
                        </div>
                    `;
                }}

                if (edge.doc_title || edge.doc_id) {{
                    html += `
                        <div class="section-label">Official Source Article</div>
                        <div class="doc-card">
                            <div class="doc-card-title">${{edge.doc_title || 'Government Administrative Record'}}</div>
                            <div style="font-size:11px; color:{TEXT_MUTED}; margin-top: 4px;">
                                <strong>Agency:</strong> ${{edge.doc_source || 'Government Web'}} &nbsp;|&nbsp; 
                                <strong>Lang:</strong> ${{edge.language || 'EN'}} &nbsp;|&nbsp; 
                                <strong>ID:</strong> ${{edge.doc_id}}
                            </div>
                            ${{edge.doc_url ? `<div style="margin-top:6px;"><a href="${{edge.doc_url}}" target="_blank" style="color:{ACCENT_PRIMARY}; font-size:11px; text-decoration:none;">View Official Source URL ↗</a></div>` : ''}}
                        </div>
                    `;
                }}

                body.innerHTML = html;
                side.classList.add('open');
            }}
        </script>
    </body>
    </html>
    """

    components.html(html_code, height=height + 15)

