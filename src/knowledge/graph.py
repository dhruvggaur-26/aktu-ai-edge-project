"""Knowledge Graph builder and query service for SentiEdge AI."""

from typing import Any, Dict, List, Optional
from src.knowledge.db import KnowledgeBaseDB


class KnowledgeGraphService:
    def __init__(self, db: KnowledgeBaseDB):
        self.db = db

    def get_relationship_subgraph(
        self,
        relation_type: Optional[str] = None,
        entity_filter: Optional[str] = None,
        language: Optional[str] = None,
        limit: int = 100,
    ) -> Dict[str, Any]:
        """
        Extract nodes and edges representing extracted semantic relationships
        for graph visualization, enriched with entity categories, connectivity degrees,
        associated documents, and evidence clauses.
        """
        conditions = []
        params = []

        if relation_type and relation_type.strip().lower() != "all" and relation_type.strip().lower() != "all relationships":
            conditions.append("r.relation = ?")
            params.append(relation_type.strip())

        if entity_filter and entity_filter.strip():
            ef = f"%{entity_filter.strip()}%"
            conditions.append("(r.subject LIKE ? OR r.object LIKE ?)")
            params.extend([ef, ef])

        if language and language.strip().lower() not in ["all", "all languages"]:
            lang_code = language.strip().split()[0].lower()
            conditions.append("(r.language = ? OR d.language = ?)")
            params.extend([lang_code, lang_code])

        where_clause = ""
        if conditions:
            where_clause = "WHERE " + " AND ".join(conditions)

        sql = f"""
        SELECT r.id, r.doc_id, r.subject, r.relation, r.object, r.evidence, r.language,
               d.title, d.source, d.url, d.sentiment
        FROM relationships r
        LEFT JOIN documents d ON r.doc_id = d.id
        {where_clause}
        ORDER BY r.id ASC
        LIMIT ?
        """
        params.append(limit)

        raw_edges = []
        nodes_map = {}
        unique_entity_names = set()

        with self.db.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(sql, params)
            rows = cursor.fetchall()

            for row in rows:
                subj = row["subject"].strip()
                rel = row["relation"].strip()
                obj = row["object"].strip()
                doc_id = row["doc_id"]
                ev = row["evidence"] or ""
                doc_title = row["title"] or "Government Press Release"
                doc_source = row["source"] or "Government Portal"
                doc_url = row["url"] or ""
                doc_lang = str(row["language"] or "en").upper()

                if not subj or not obj:
                    continue

                unique_entity_names.add(subj)
                unique_entity_names.add(obj)

                edge_dict = {
                    "id": f"e_{row['id']}",
                    "source": subj,
                    "target": obj,
                    "label": rel,
                    "doc_id": doc_id,
                    "doc_title": doc_title,
                    "doc_source": doc_source,
                    "doc_url": doc_url,
                    "language": doc_lang,
                    "evidence": ev,
                }
                raw_edges.append(edge_dict)

            # Batch lookup entity labels from entities table
            entity_label_map = {}
            if unique_entity_names:
                name_list = list(unique_entity_names)
                # SQLite allows up to 999 parameters; chunk if necessary
                chunk_size = 400
                for i in range(0, len(name_list), chunk_size):
                    chunk = name_list[i:i + chunk_size]
                    placeholders = ",".join(["?"] * len(chunk))
                    cursor.execute(f"""
                        SELECT entity_text, entity_label, COUNT(*) as cnt
                        FROM entities
                        WHERE entity_text IN ({placeholders})
                        GROUP BY entity_text, entity_label
                        ORDER BY cnt DESC
                    """, chunk)
                    for erow in cursor.fetchall():
                        etext = erow[0]
                        elabel = erow[1]
                        if etext not in entity_label_map:
                            entity_label_map[etext] = elabel

            # Batch lookup associated documents for top entities
            doc_map = {}
            concept_map = {}
            if unique_entity_names:
                name_list = list(unique_entity_names)
                chunk = name_list[:150]
                placeholders = ",".join(["?"] * len(chunk))
                cursor.execute(f"""
                    SELECT e.entity_text, d.id, d.title, d.source, d.language, d.sentiment
                    FROM entities e
                    JOIN documents d ON e.doc_id = d.id
                    WHERE e.entity_text IN ({placeholders})
                    ORDER BY d.id DESC
                    LIMIT 400
                """, chunk)
                for drow in cursor.fetchall():
                    etext = drow[0]
                    if etext not in doc_map:
                        doc_map[etext] = []
                    if len(doc_map[etext]) < 4:
                        doc_map[etext].append({
                            "id": drow[1],
                            "title": (drow[2] or "Document")[:65],
                            "source": drow[3] or "Web",
                            "language": str(drow[4] or "en").upper(),
                            "sentiment": str(drow[5] or "neutral").capitalize(),
                        })

                # Mapped concepts
                cursor.execute(f"""
                    SELECT e.entity_text, c.concept_name, ROUND(AVG(c.score), 2) as avg_score
                    FROM entities e
                    JOIN concepts c ON e.doc_id = c.doc_id
                    WHERE e.entity_text IN ({placeholders})
                    GROUP BY e.entity_text, c.concept_name
                    ORDER BY COUNT(*) DESC
                    LIMIT 300
                """, chunk)
                for crow in cursor.fetchall():
                    etext = crow[0]
                    if etext not in concept_map:
                        concept_map[etext] = []
                    if len(concept_map[etext]) < 4:
                        concept_map[etext].append({
                            "concept": crow[1],
                            "score": float(crow[2] or 0.0),
                        })

        # Calculate in-degree, out-degree, and relations per node
        node_degrees = {name: {"in": 0, "out": 0, "in_rels": [], "out_rels": []} for name in unique_entity_names}
        for e in raw_edges:
            s = e["source"]
            t = e["target"]
            if s in node_degrees:
                node_degrees[s]["out"] += 1
                node_degrees[s]["out_rels"].append({
                    "target": t,
                    "relation": e["label"],
                    "evidence": e["evidence"],
                    "doc_title": e["doc_title"],
                    "doc_id": e["doc_id"],
                })
            if t in node_degrees:
                node_degrees[t]["in"] += 1
                node_degrees[t]["in_rels"].append({
                    "source": s,
                    "relation": e["label"],
                    "evidence": e["evidence"],
                    "doc_title": e["doc_title"],
                    "doc_id": e["doc_id"],
                })

        for name in unique_entity_names:
            deg_info = node_degrees.get(name, {"in": 0, "out": 0, "in_rels": [], "out_rels": []})
            total_deg = deg_info["in"] + deg_info["out"]
            raw_category = entity_label_map.get(name, "ENTITY")
            # Determine size dynamically by degree
            node_size = max(14, min(36, 14 + total_deg * 3))

            nodes_map[name] = {
                "id": name,
                "label": name,
                "type": "entity",
                "category": raw_category,
                "size": node_size,
                "degree": total_deg,
                "in_degree": deg_info["in"],
                "out_degree": deg_info["out"],
                "incoming_relations": deg_info["in_rels"][:10],
                "outgoing_relations": deg_info["out_rels"][:10],
                "associated_docs": doc_map.get(name, []),
                "concepts": concept_map.get(name, []),
            }

        # Calculate topology metrics
        total_n = len(nodes_map)
        total_e = len(raw_edges)
        density = (2.0 * total_e) / (total_n * (total_n - 1)) if total_n > 1 else 0.0
        avg_deg = (2.0 * total_e / total_n) if total_n > 0 else 0.0
        top_hubs = sorted(nodes_map.values(), key=lambda n: n["degree"], reverse=True)[:10]

        return {
            "nodes": list(nodes_map.values()),
            "edges": raw_edges,
            "total_nodes": total_n,
            "total_edges": total_e,
            "density": round(density, 4),
            "avg_degree": round(avg_deg, 2),
            "top_hubs": top_hubs,
        }

    def get_entity_ego_network(self, entity_name: str, max_hops: int = 1, limit: int = 60) -> Dict[str, Any]:
        """
        Build an ego network centered around a single key entity, showing its 1-hop
        or 2-hop relational neighborhood and associated documents.
        """
        ent = entity_name.strip()
        if not ent:
            return self.get_relationship_subgraph(limit=limit)

        nodes_map = {}
        edges = []
        hop1_neighbors = set()

        with self.db.get_connection() as conn:
            cursor = conn.cursor()

            # 1-hop edges
            cursor.execute("""
                SELECT r.id, r.doc_id, r.subject, r.relation, r.object, r.evidence, r.language,
                       d.title, d.source, d.url, d.sentiment
                FROM relationships r
                LEFT JOIN documents d ON r.doc_id = d.id
                WHERE r.subject = ? OR r.object = ?
                ORDER BY r.id ASC
                LIMIT ?
            """, (ent, ent, limit))
            hop1_rows = cursor.fetchall()

            for r in hop1_rows:
                s = r["subject"].strip()
                rel = r["relation"].strip()
                o = r["object"].strip()
                edges.append({
                    "id": f"e_{r['id']}",
                    "source": s,
                    "target": o,
                    "label": rel,
                    "doc_id": r["doc_id"],
                    "doc_title": r["title"] or "Government Document",
                    "doc_source": r["source"] or "Portal",
                    "doc_url": r["url"] or "",
                    "language": str(r["language"] or "en").upper(),
                    "evidence": r["evidence"] or "",
                })
                hop1_neighbors.add(s)
                hop1_neighbors.add(o)

            # If 2 hops requested, find edges among neighbors
            if max_hops >= 2 and hop1_neighbors and len(hop1_neighbors) < 50:
                placeholders = ",".join(["?"] * len(hop1_neighbors))
                cursor.execute(f"""
                    SELECT r.id, r.doc_id, r.subject, r.relation, r.object, r.evidence, r.language,
                           d.title, d.source, d.url, d.sentiment
                    FROM relationships r
                    LEFT JOIN documents d ON r.doc_id = d.id
                    WHERE (r.subject IN ({placeholders}) OR r.object IN ({placeholders}))
                      AND r.subject != ? AND r.object != ?
                    ORDER BY r.id ASC
                    LIMIT 40
                """, list(hop1_neighbors) + list(hop1_neighbors) + [ent, ent])
                for r in cursor.fetchall():
                    s = r["subject"].strip()
                    rel = r["relation"].strip()
                    o = r["object"].strip()
                    edges.append({
                        "id": f"e_h2_{r['id']}",
                        "source": s,
                        "target": o,
                        "label": rel,
                        "doc_id": r["doc_id"],
                        "doc_title": r["title"] or "Government Document",
                        "doc_source": r["source"] or "Portal",
                        "doc_url": r["url"] or "",
                        "language": str(r["language"] or "en").upper(),
                        "evidence": r["evidence"] or "",
                    })
                    hop1_neighbors.add(s)
                    hop1_neighbors.add(o)

        # Batch lookup categories
        all_names = list(hop1_neighbors | {ent})
        return self._enrich_nodes_and_build_subgraph(all_names, edges, ego_center=ent)

    def get_document_subgraph(self, doc_id: str) -> Dict[str, Any]:
        """
        Build a complete 1-hop knowledge subgraph around a single government document:
        Document Node (Center) -> Mentions -> Entity Nodes (Person, Org, Loc)
        Document Node -> Has Concept -> Governance Concepts
        Entity -> Relates To -> Entity (triples mined from this document)
        """
        doc = self.db.get_document(doc_id.strip())
        if not doc:
            return {"nodes": [], "edges": [], "total_nodes": 0, "total_edges": 0}

        doc_title = doc.get("title") or doc_id
        nodes_map = {
            doc_id: {
                "id": doc_id,
                "label": doc_title[:32] + ("..." if len(doc_title) > 32 else ""),
                "full_title": doc_title,
                "type": "document",
                "category": "DOCUMENT",
                "size": 32,
                "degree": 0,
                "source": doc.get("source", "Web"),
                "language": str(doc.get("language", "en")).upper(),
                "sentiment": str(doc.get("sentiment", "neutral")).capitalize(),
                "associated_docs": [{"id": doc_id, "title": doc_title, "source": doc.get("source"), "language": doc.get("language"), "sentiment": doc.get("sentiment")}],
                "incoming_relations": [],
                "outgoing_relations": [],
                "concepts": [],
            }
        }
        edges = []

        with self.db.get_connection() as conn:
            cursor = conn.cursor()

            # 1. Extracted Entities
            cursor.execute("""
                SELECT entity_text, entity_label, COUNT(*) as cnt
                FROM entities
                WHERE doc_id = ?
                GROUP BY entity_text, entity_label
                ORDER BY cnt DESC
                LIMIT 25
            """, (doc_id,))
            for erow in cursor.fetchall():
                etext = erow[0].strip()
                elabel = erow[1]
                if etext not in nodes_map:
                    nodes_map[etext] = {
                        "id": etext,
                        "label": etext,
                        "type": "entity",
                        "category": elabel,
                        "size": 18,
                        "degree": 1,
                        "associated_docs": [{"id": doc_id, "title": doc_title, "source": doc.get("source"), "language": doc.get("language"), "sentiment": doc.get("sentiment")}],
                        "incoming_relations": [],
                        "outgoing_relations": [],
                        "concepts": [],
                    }
                edges.append({
                    "id": f"e_doc_{etext}",
                    "source": doc_id,
                    "target": etext,
                    "label": "mentions",
                    "doc_id": doc_id,
                    "doc_title": doc_title,
                    "evidence": f"Mentioned in document '{doc_title}'",
                })

            # 2. Associated Concepts
            cursor.execute("""
                SELECT concept_name, score
                FROM concepts
                WHERE doc_id = ?
                ORDER BY score DESC
                LIMIT 8
            """, (doc_id,))
            for crow in cursor.fetchall():
                cname = crow[0].strip()
                cscore = float(crow[1] or 0.0)
                nodes_map[cname] = {
                    "id": cname,
                    "label": cname,
                    "type": "concept",
                    "category": "CONCEPT",
                    "size": 22,
                    "degree": 1,
                    "score": cscore,
                    "associated_docs": [{"id": doc_id, "title": doc_title, "source": doc.get("source"), "language": doc.get("language"), "sentiment": doc.get("sentiment")}],
                    "incoming_relations": [],
                    "outgoing_relations": [],
                    "concepts": [{"concept": cname, "score": cscore}],
                }
                edges.append({
                    "id": f"e_doc_c_{cname}",
                    "source": doc_id,
                    "target": cname,
                    "label": f"mapped_to ({cscore:.2f})",
                    "doc_id": doc_id,
                    "doc_title": doc_title,
                    "evidence": f"Vector cosine similarity: {cscore:.4f}",
                })

            # 3. Relational triples in this document
            cursor.execute("""
                SELECT id, subject, relation, object, evidence
                FROM relationships
                WHERE doc_id = ?
                LIMIT 15
            """, (doc_id,))
            for rrow in cursor.fetchall():
                subj = rrow[1].strip()
                rel = rrow[2].strip()
                obj = rrow[3].strip()
                ev = rrow[4] or ""
                if subj in nodes_map and obj in nodes_map:
                    edges.append({
                        "id": f"e_triple_{rrow[0]}",
                        "source": subj,
                        "target": obj,
                        "label": rel,
                        "doc_id": doc_id,
                        "doc_title": doc_title,
                        "evidence": ev,
                    })

        nodes_map[doc_id]["degree"] = len(edges)
        return {
            "nodes": list(nodes_map.values()),
            "edges": edges,
            "total_nodes": len(nodes_map),
            "total_edges": len(edges),
            "density": 0.05,
            "avg_degree": round(len(edges) * 2 / max(1, len(nodes_map)), 2),
            "top_hubs": [nodes_map[doc_id]],
        }

    def _enrich_nodes_and_build_subgraph(self, all_names: List[str], edges: List[Dict[str, Any]], ego_center: Optional[str] = None) -> Dict[str, Any]:
        """Helper to batch enrich nodes with labels, degrees, and associated documents."""
        nodes_map = {}
        with self.db.get_connection() as conn:
            cursor = conn.cursor()
            entity_label_map = {}
            if all_names:
                placeholders = ",".join(["?"] * len(all_names))
                cursor.execute(f"""
                    SELECT entity_text, entity_label, COUNT(*) as cnt
                    FROM entities
                    WHERE entity_text IN ({placeholders})
                    GROUP BY entity_text, entity_label
                    ORDER BY cnt DESC
                """, all_names)
                for erow in cursor.fetchall():
                    etext, elabel = erow[0], erow[1]
                    if etext not in entity_label_map:
                        entity_label_map[etext] = elabel

            # Degree computation
            node_degrees = {name: {"in": 0, "out": 0, "in_rels": [], "out_rels": []} for name in all_names}
            for e in edges:
                s, t = e["source"], e["target"]
                if s in node_degrees:
                    node_degrees[s]["out"] += 1
                    node_degrees[s]["out_rels"].append({"target": t, "relation": e["label"], "evidence": e.get("evidence", "")})
                if t in node_degrees:
                    node_degrees[t]["in"] += 1
                    node_degrees[t]["in_rels"].append({"source": s, "relation": e["label"], "evidence": e.get("evidence", "")})

            for name in all_names:
                deg_info = node_degrees.get(name, {"in": 0, "out": 0, "in_rels": [], "out_rels": []})
                tot_deg = deg_info["in"] + deg_info["out"]
                is_ego = (name == ego_center)
                size = 36 if is_ego else max(14, min(30, 14 + tot_deg * 3))
                nodes_map[name] = {
                    "id": name,
                    "label": name,
                    "type": "entity",
                    "category": entity_label_map.get(name, "ENTITY"),
                    "size": size,
                    "degree": tot_deg,
                    "is_ego": is_ego,
                    "in_degree": deg_info["in"],
                    "out_degree": deg_info["out"],
                    "incoming_relations": deg_info["in_rels"][:8],
                    "outgoing_relations": deg_info["out_rels"][:8],
                    "associated_docs": [],
                    "concepts": [],
                }

        return {
            "nodes": list(nodes_map.values()),
            "edges": edges,
            "total_nodes": len(nodes_map),
            "total_edges": len(edges),
            "density": round((2.0 * len(edges)) / (len(nodes_map) * (len(nodes_map) - 1)), 4) if len(nodes_map) > 1 else 0.0,
            "avg_degree": round(2.0 * len(edges) / max(1, len(nodes_map)), 2),
            "top_hubs": sorted(nodes_map.values(), key=lambda n: n["degree"], reverse=True)[:5],
        }

    def get_graph_topology_metrics(self) -> Dict[str, Any]:
        """Compute high-level network topology metrics across the complete Knowledge Base."""
        with self.db.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT COUNT(*) FROM relationships")
            total_rels = cursor.fetchone()[0]

            cursor.execute("SELECT COUNT(DISTINCT subject) + COUNT(DISTINCT object) FROM relationships")
            raw_entities = cursor.fetchone()[0]

            cursor.execute("SELECT COUNT(DISTINCT relation) FROM relationships")
            unique_rel_types = cursor.fetchone()[0]

            cursor.execute("""
                SELECT subject as entity_name, COUNT(*) as cnt
                FROM relationships
                GROUP BY subject
                ORDER BY cnt DESC
                LIMIT 8
            """)
            top_sources = cursor.fetchall()

            cursor.execute("""
                SELECT object as entity_name, COUNT(*) as cnt
                FROM relationships
                GROUP BY object
                ORDER BY cnt DESC
                LIMIT 8
            """)
            top_targets = cursor.fetchall()

        return {
            "total_relationships": total_rels,
            "unique_relation_types": unique_rel_types,
            "top_source_hubs": [{"name": r[0], "count": r[1]} for r in top_sources],
            "top_target_hubs": [{"name": r[0], "count": r[1]} for r in top_targets],
        }

    def get_concept_entity_graph(self, top_n_concepts: int = 5, top_n_entities: int = 20) -> Dict[str, Any]:
        """
        Construct a bipartite graph linking top concepts to their associated entities
        across documents.
        """
        nodes_map = {}
        edges = []

        with self.db.get_connection() as conn:
            cursor = conn.cursor()

            # Find top concepts
            cursor.execute("""
            SELECT concept_name, COUNT(*) as cnt 
            FROM concepts 
            GROUP BY concept_name 
            ORDER BY cnt DESC LIMIT ?
            """, (top_n_concepts,))
            top_concepts = [r[0] for r in cursor.fetchall()]

            for concept in top_concepts:
                nodes_map[concept] = {
                    "id": concept,
                    "label": concept,
                    "type": "concept",
                    "category": "CONCEPT",
                    "size": 26,
                    "degree": 0,
                    "incoming_relations": [],
                    "outgoing_relations": [],
                    "associated_docs": [],
                    "concepts": [{"concept": concept, "score": 1.0}],
                }

                # Find top co-occurring entities for this concept via doc_id
                cursor.execute("""
                SELECT e.entity_text, e.entity_label, COUNT(*) as co_cnt
                FROM entities e
                JOIN concepts c ON e.doc_id = c.doc_id
                WHERE c.concept_name = ?
                GROUP BY e.entity_text, e.entity_label
                ORDER BY co_cnt DESC LIMIT ?
                """, (concept, top_n_entities // len(top_concepts) + 2))

                for row in cursor.fetchall():
                    ent_text = row[0]
                    ent_label = row[1]
                    weight = row[2]

                    if ent_text not in nodes_map:
                        nodes_map[ent_text] = {
                            "id": ent_text,
                            "label": ent_text,
                            "type": "entity",
                            "category": ent_label or "ENTITY",
                            "size": 16,
                            "degree": 0,
                            "incoming_relations": [],
                            "outgoing_relations": [],
                            "associated_docs": [],
                            "concepts": [{"concept": concept, "score": float(weight)}],
                        }

                    nodes_map[concept]["degree"] = nodes_map[concept].get("degree", 0) + 1
                    nodes_map[ent_text]["degree"] = nodes_map[ent_text].get("degree", 0) + 1

                    edges.append({
                        "id": f"{concept}_{ent_text}",
                        "source": concept,
                        "target": ent_text,
                        "label": "associated_with",
                        "weight": weight,
                        "evidence": f"Frequent co-occurrence in government publications ({weight} mentions)",
                    })

        return {
            "nodes": list(nodes_map.values()),
            "edges": edges,
            "total_nodes": len(nodes_map),
            "total_edges": len(edges),
        }

    def export_neo4j_cypher(self, limit: int = 150) -> str:
        """
        Generate executable Neo4j Cypher script to instantiate the Knowledge Graph
        in Neo4j with Document, Entity, and Concept nodes and their relationships.
        """
        lines = [
            "// =================================================================",
            "// SentiEdge AI — Neo4j Knowledge Graph Ingestion Script",
            "// Generated automatically from Knowledge Base Management Module",
            "// =================================================================",
            "CREATE CONSTRAINT document_id IF NOT EXISTS FOR (d:Document) REQUIRE d.id IS UNIQUE;",
            "CREATE CONSTRAINT entity_name IF NOT EXISTS FOR (e:Entity) REQUIRE e.name IS UNIQUE;",
            "CREATE CONSTRAINT concept_name IF NOT EXISTS FOR (c:Concept) REQUIRE c.name IS UNIQUE;",
            "",
        ]

        with self.db.get_connection() as conn:
            cursor = conn.cursor()

            # 1. Documents
            cursor.execute("SELECT id, title, source, language, sentiment, sentiment_confidence FROM documents LIMIT ?", (limit,))
            for doc in cursor.fetchall():
                doc_id = doc["id"].replace("'", "\\'")
                title = (doc["title"] or "").replace("'", "\\'")[:80]
                source = (doc["source"] or "").replace("'", "\\'")
                lang = doc["language"] or "en"
                sent = doc["sentiment"] or "neutral"
                conf = float(doc["sentiment_confidence"] or 0.0)
                lines.append(
                    f"MERGE (d:Document {{id: '{doc_id}'}}) "
                    f"SET d.title = '{title}', d.source = '{source}', d.language = '{lang}', "
                    f"d.sentiment = '{sent}', d.confidence = {conf};"
                )

            # 2. Semantic Relationships (Entity -> Entity)
            cursor.execute("SELECT subject, relation, object FROM relationships LIMIT ?", (limit * 2,))
            for r in cursor.fetchall():
                subj = r["subject"].replace("'", "\\'").strip()
                rel = r["relation"].upper().replace(" ", "_").strip()
                obj = r["object"].replace("'", "\\'").strip()
                if subj and rel and obj:
                    lines.append(
                        f"MERGE (s:Entity {{name: '{subj}'}}) "
                        f"MERGE (o:Entity {{name: '{obj}'}}) "
                        f"MERGE (s)-[:{rel}]->(o);"
                    )

            # 3. Document to Concept links
            cursor.execute("SELECT doc_id, concept_name, score FROM concepts LIMIT ?", (limit * 2,))
            for c in cursor.fetchall():
                d_id = c["doc_id"].replace("'", "\\'")
                c_name = c["concept_name"].replace("'", "\\'")
                c_score = float(c["score"] or 0.0)
                lines.append(
                    f"MERGE (c:Concept {{name: '{c_name}'}}) "
                    f"WITH c MATCH (d:Document {{id: '{d_id}'}}) "
                    f"MERGE (d)-[:HAS_CONCEPT {{score: {c_score}}}]->(c);"
                )

        return "\n".join(lines)

    def export_rdf_turtle(self, limit: int = 150) -> str:
        """
        Serialize Knowledge Base into W3C RDF Turtle format.
        """
        import re

        def clean_uri(text: str) -> str:
            safe = re.sub(r"[^\w\d_]", "_", text.strip())
            return safe if safe else "item"

        lines = [
            "@prefix ex: <http://sentiedge.ai/ontology#> .",
            "@prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .",
            "@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .",
            "@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .",
            "",
            "# SentiEdge AI RDF Knowledge Representation",
            "",
        ]

        with self.db.get_connection() as conn:
            cursor = conn.cursor()

            # Documents
            cursor.execute("SELECT id, title, language, sentiment FROM documents LIMIT ?", (limit,))
            for doc in cursor.fetchall():
                d_uri = clean_uri(doc["id"])
                title = (doc["title"] or "").replace('"', '\\"')[:80]
                lang = doc["language"] or "en"
                sent = doc["sentiment"] or "neutral"
                lines.append(f"ex:{d_uri} a ex:Document ;")
                lines.append(f'    ex:title "{title}" ;')
                lines.append(f'    ex:language "{lang}" ;')
                lines.append(f'    ex:sentiment "{sent}" .')
                lines.append("")

            # Relationships
            cursor.execute("SELECT subject, relation, object FROM relationships LIMIT ?", (limit * 2,))
            for r in cursor.fetchall():
                s_uri = clean_uri(r["subject"])
                rel_pred = clean_uri(r["relation"])
                o_uri = clean_uri(r["object"])
                lines.append(f"ex:{s_uri} ex:{rel_pred} ex:{o_uri} .")

        return "\n".join(lines)

