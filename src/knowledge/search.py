"""Search and retrieval engine for SentiEdge AI Knowledge Base."""

import json
from typing import Any, Dict, List, Optional
from src.knowledge.db import KnowledgeBaseDB


class KnowledgeSearchEngine:
    def __init__(self, db: KnowledgeBaseDB):
        self.db = db

    def search(
        self,
        query: Optional[str] = None,
        language: Optional[str] = None,
        source: Optional[str] = None,
        sentiment: Optional[str] = None,
        concept: Optional[str] = None,
        entity: Optional[str] = None,
        limit: int = 50,
        offset: int = 0,
    ) -> Dict[str, Any]:
        """
        Execute a multi-criteria faceted search query across documents,
        entities, concepts, and full text.
        """
        conditions = []
        params = []

        # Free text search across title and text
        if query and query.strip():
            q_clean = f"%{query.strip()}%"
            conditions.append("(d.title LIKE ? OR d.text LIKE ?)")
            params.extend([q_clean, q_clean])

        if language and language.strip().lower() != "all":
            conditions.append("d.language = ?")
            params.append(language.strip().lower())

        if source and source.strip() != "All":
            conditions.append("d.source = ?")
            params.append(source.strip())

        if sentiment and sentiment.strip().lower() != "all":
            conditions.append("d.sentiment = ?")
            params.append(sentiment.strip().lower())

        if concept and concept.strip() != "All":
            conditions.append("""
            d.id IN (
                SELECT doc_id FROM concepts WHERE concept_name LIKE ?
            )
            """)
            params.append(f"%{concept.strip()}%")

        if entity and entity.strip():
            conditions.append("""
            d.id IN (
                SELECT doc_id FROM entities WHERE entity_text LIKE ?
            )
            """)
            params.append(f"%{entity.strip()}%")

        where_clause = ""
        if conditions:
            where_clause = "WHERE " + " AND ".join(conditions)

        # Count total matching query
        count_sql = f"SELECT COUNT(*) FROM documents d {where_clause}"
        data_sql = f"""
        SELECT d.id, d.title, d.text, d.source, d.url, d.language, 
               d.category, d.department, d.date_collected, d.sentiment, 
               d.sentiment_confidence, d.raw_nlp_json
        FROM documents d
        {where_clause}
        ORDER BY d.id ASC
        LIMIT ? OFFSET ?
        """

        with self.db.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(count_sql, params)
            total_matches = cursor.fetchone()[0]

            data_params = params + [limit, offset]
            cursor.execute(data_sql, data_params)
            rows = cursor.fetchall()

            records = []
            for row in rows:
                doc = dict(row)
                if doc.get("raw_nlp_json"):
                    try:
                        doc["nlp_results"] = json.loads(doc["raw_nlp_json"])
                    except Exception:
                        doc["nlp_results"] = {}
                records.append(doc)

        return {
            "total_matches": total_matches,
            "limit": limit,
            "offset": offset,
            "records": records,
        }

    def semantic_search(
        self,
        query: str,
        limit: int = 15,
        language: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Dense Cross-Lingual Semantic Search using intfloat/multilingual-e5-base.
        Matches freeform queries across Hindi, English, and Marathi documents.
        """
        import numpy as np
        from pathlib import Path

        cache_path = Path("data/knowledge_base_embeddings.npz")
        is_prod_db = Path(self.db.db_path).name == "knowledge_base.db"
        if not cache_path.exists() or not query.strip() or not is_prod_db:
            # Fallback to lexical search
            res = self.search(query=query, limit=limit, language=language)
            return res.get("records", [])

        try:
            from src.nlp.concepts import get_concept_model
            model = get_concept_model()
            q_vec = model.encode("query: " + query.strip(), normalize_embeddings=True)

            data = np.load(cache_path, allow_pickle=True)
            doc_ids = data["ids"]
            embeddings = data["embeddings"]
            languages = data["languages"]

            scores = np.dot(embeddings, q_vec)

            # Filter by language if specified
            valid_indices = np.arange(len(doc_ids))
            if language and language.strip().lower() != "all":
                target_lang = language.strip().lower()
                valid_indices = np.where(languages == target_lang)[0]

            if len(valid_indices) == 0:
                return []

            filtered_scores = scores[valid_indices]
            top_sub_idx = np.argsort(filtered_scores)[::-1][:limit]
            top_indices = valid_indices[top_sub_idx]

            matched_ids = [str(doc_ids[i]) for i in top_indices]
            sim_map = {str(doc_ids[i]): round(float(scores[i]), 4) for i in top_indices}

            # Retrieve full document metadata in sorted relevance order
            placeholders = ",".join("?" for _ in matched_ids)
            sql = f"""
            SELECT d.id, d.title, d.text, d.source, d.url, d.language, 
                   d.category, d.department, d.date_collected, d.sentiment, 
                   d.sentiment_confidence, d.raw_nlp_json
            FROM documents d
            WHERE d.id IN ({placeholders})
            """
            docs_map = {}
            with self.db.get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute(sql, matched_ids)
                for row in cursor.fetchall():
                    doc = dict(row)
                    if doc.get("raw_nlp_json"):
                        try:
                            doc["nlp_results"] = json.loads(doc["raw_nlp_json"])
                        except Exception:
                            doc["nlp_results"] = {}
                    docs_map[doc["id"]] = doc

            # Order by score descending
            ranked_records = []
            for doc_id in matched_ids:
                if doc_id in docs_map:
                    doc = docs_map[doc_id]
                    doc["semantic_score"] = sim_map.get(doc_id, 0.0)
                    ranked_records.append(doc)

            return ranked_records
        except Exception as exc:
            print(f"[Warning] Semantic search fallback: {exc}")
            res = self.search(query=query, limit=limit, language=language)
            return res.get("records", [])


# Alias for convenience and backward compatibility
SearchEngine = KnowledgeSearchEngine
