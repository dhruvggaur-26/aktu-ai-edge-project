"""Knowledge Base database manager for SentiEdge AI."""

import json
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional


DEFAULT_DB_PATH = Path("data/knowledge_base.db")


class KnowledgeBaseDB:
    def __init__(self, db_path: Path = DEFAULT_DB_PATH):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def get_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self):
        with self.get_connection() as conn:
            cursor = conn.cursor()

            # Documents table
            cursor.execute("""
            CREATE TABLE IF NOT EXISTS documents (
                id TEXT PRIMARY KEY,
                title TEXT,
                text TEXT NOT NULL,
                source TEXT,
                url TEXT,
                language TEXT,
                category TEXT,
                department TEXT,
                date_collected TEXT,
                sentiment TEXT,
                sentiment_confidence REAL,
                raw_nlp_json TEXT
            )
            """)

            # Entities table
            cursor.execute("""
            CREATE TABLE IF NOT EXISTS entities (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                doc_id TEXT NOT NULL,
                entity_text TEXT NOT NULL,
                entity_label TEXT NOT NULL,
                FOREIGN KEY (doc_id) REFERENCES documents (id) ON DELETE CASCADE
            )
            """)

            # Concepts table
            cursor.execute("""
            CREATE TABLE IF NOT EXISTS concepts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                doc_id TEXT NOT NULL,
                concept_name TEXT NOT NULL,
                score REAL NOT NULL,
                FOREIGN KEY (doc_id) REFERENCES documents (id) ON DELETE CASCADE
            )
            """)

            # Keywords table
            cursor.execute("""
            CREATE TABLE IF NOT EXISTS keywords (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                doc_id TEXT NOT NULL,
                keyword TEXT NOT NULL,
                score REAL NOT NULL,
                FOREIGN KEY (doc_id) REFERENCES documents (id) ON DELETE CASCADE
            )
            """)

            # Relationships table
            cursor.execute("""
            CREATE TABLE IF NOT EXISTS relationships (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                doc_id TEXT NOT NULL,
                subject TEXT NOT NULL,
                relation TEXT NOT NULL,
                object TEXT NOT NULL,
                evidence TEXT,
                language TEXT,
                FOREIGN KEY (doc_id) REFERENCES documents (id) ON DELETE CASCADE
            )
            """)

            # Indices for rapid querying
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_docs_lang ON documents (language)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_docs_source ON documents (source)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_docs_sentiment ON documents (sentiment)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_entities_text ON entities (entity_text)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_entities_label ON entities (entity_label)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_concepts_name ON concepts (concept_name)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_keywords_kw ON keywords (keyword)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_rel_subj ON relationships (subject)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_rel_obj ON relationships (object)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_rel_type ON relationships (relation)")

            conn.commit()

    def insert_record(self, record: Dict[str, Any]):
        doc_id = str(record.get("ID") or "")
        if not doc_id:
            return

        title = record.get("Title") or ""
        text = record.get("Text") or ""
        source = record.get("Source") or ""
        url = record.get("Url") or ""
        category = record.get("Category") or ""
        department = record.get("Department") or ""
        date_collected = record.get("Date_collected") or ""

        nlp = record.get("nlp_results", {})
        language = (
            nlp.get("language")
            or record.get("Detected_Language")
            or record.get("Language")
            or "en"
        ).strip().lower()

        sentiment_info = nlp.get("sentiment") or {}
        sentiment = sentiment_info.get("sentiment") or "neutral"
        sentiment_conf = sentiment_info.get("confidence") or 0.0

        raw_nlp_json = json.dumps(nlp, ensure_ascii=False)

        with self.get_connection() as conn:
            cursor = conn.cursor()

            # Insert/replace document
            cursor.execute("""
            INSERT OR REPLACE INTO documents 
            (id, title, text, source, url, language, category, department, date_collected, sentiment, sentiment_confidence, raw_nlp_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                doc_id, title, text, source, url, language, category, department,
                date_collected, sentiment, sentiment_conf, raw_nlp_json
            ))

            # Delete old related records if replacing
            cursor.execute("DELETE FROM entities WHERE doc_id = ?", (doc_id,))
            cursor.execute("DELETE FROM concepts WHERE doc_id = ?", (doc_id,))
            cursor.execute("DELETE FROM keywords WHERE doc_id = ?", (doc_id,))
            cursor.execute("DELETE FROM relationships WHERE doc_id = ?", (doc_id,))

            # Insert entities
            ner_data = nlp.get("ner", {})
            ent_list = ner_data.get("entities", []) if isinstance(ner_data, dict) else []
            for ent in ent_list:
                if isinstance(ent, dict):
                    ent_text = ent.get("text", "").strip()
                    ent_label = ent.get("label", "ENTITY").strip()
                    if ent_text:
                        cursor.execute(
                            "INSERT INTO entities (doc_id, entity_text, entity_label) VALUES (?, ?, ?)",
                            (doc_id, ent_text, ent_label)
                        )

            # Insert concepts
            concept_data = nlp.get("concepts", {})
            conc_list = concept_data.get("concepts", []) if isinstance(concept_data, dict) else []
            for conc in conc_list:
                if isinstance(conc, dict):
                    c_name = conc.get("concept", "").strip()
                    c_score = float(conc.get("score", 0.0))
                    if c_name:
                        cursor.execute(
                            "INSERT INTO concepts (doc_id, concept_name, score) VALUES (?, ?, ?)",
                            (doc_id, c_name, c_score)
                        )

            # Insert keywords
            kw_data = nlp.get("keywords", {})
            kw_list = kw_data.get("keywords", []) if isinstance(kw_data, dict) else []
            for kw in kw_list:
                if isinstance(kw, dict):
                    k_word = kw.get("keyword", "").strip()
                    k_score = float(kw.get("score", 0.0))
                    if k_word:
                        cursor.execute(
                            "INSERT INTO keywords (doc_id, keyword, score) VALUES (?, ?, ?)",
                            (doc_id, k_word, k_score)
                        )

            # Insert relationships
            rel_data = nlp.get("semantic", {})
            rel_list = rel_data.get("relationships", []) if isinstance(rel_data, dict) else []
            for rel in rel_list:
                if isinstance(rel, dict):
                    subj = rel.get("subject", "").strip()
                    r_type = rel.get("relation", "").strip()
                    obj = rel.get("object", "").strip()
                    ev = rel.get("evidence", "")
                    r_lang = rel.get("language", language)
                    if subj and r_type and obj:
                        cursor.execute("""
                        INSERT INTO relationships (doc_id, subject, relation, object, evidence, language)
                        VALUES (?, ?, ?, ?, ?, ?)
                        """, (doc_id, subj, r_type, obj, ev, r_lang))

            conn.commit()

    def populate_from_jsonl(self, jsonl_path: Path) -> int:
        """Load and index all records from a processed JSONL dataset."""
        path = Path(jsonl_path)
        if not path.exists():
            raise FileNotFoundError(f"Dataset not found: {path}")

        count = 0
        with path.open("r", encoding="utf-8-sig") as f:
            for line in f:
                if not line.strip():
                    continue
                record = json.loads(line)
                self.insert_record(record)
                count += 1
        return count

    def get_document(self, doc_id: str) -> Optional[Dict[str, Any]]:
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM documents WHERE id = ?", (doc_id,))
            row = cursor.fetchone()
            if not row:
                return None
            doc = dict(row)
            if doc.get("raw_nlp_json"):
                try:
                    doc["nlp_results"] = json.loads(doc["raw_nlp_json"])
                except Exception:
                    doc["nlp_results"] = {}
            return doc

    def get_statistics(self) -> Dict[str, Any]:
        with self.get_connection() as conn:
            cursor = conn.cursor()

            # Total docs
            cursor.execute("SELECT COUNT(*) FROM documents")
            total_docs = cursor.fetchone()[0]

            # Language breakdown
            cursor.execute("SELECT language, COUNT(*) FROM documents GROUP BY language")
            languages = {row[0]: row[1] for row in cursor.fetchall()}

            # Source breakdown
            cursor.execute("SELECT source, COUNT(*) FROM documents GROUP BY source ORDER BY COUNT(*) DESC")
            sources = {row[0]: row[1] for row in cursor.fetchall()}

            # Sentiment breakdown
            cursor.execute("SELECT sentiment, COUNT(*) FROM documents GROUP BY sentiment")
            sentiments = {row[0]: row[1] for row in cursor.fetchall()}

            # Top entities
            cursor.execute("""
            SELECT entity_text, entity_label, COUNT(*) as count 
            FROM entities 
            GROUP BY entity_text, entity_label 
            ORDER BY count DESC LIMIT 15
            """)
            top_entities = [{"text": r[0], "label": r[1], "count": r[2]} for r in cursor.fetchall()]

            # Top concepts
            cursor.execute("""
            SELECT concept_name, COUNT(*) as count 
            FROM concepts 
            GROUP BY concept_name 
            ORDER BY count DESC LIMIT 10
            """)
            top_concepts = [{"concept": r[0], "count": r[1]} for r in cursor.fetchall()]

            # Total relationships
            cursor.execute("SELECT COUNT(*) FROM relationships")
            total_relationships = cursor.fetchone()[0]

            # Top relation types
            cursor.execute("""
            SELECT relation, COUNT(*) as count 
            FROM relationships 
            GROUP BY relation 
            ORDER BY count DESC
            """)
            top_relations = [{"relation": r[0], "count": r[1]} for r in cursor.fetchall()]

            return {
                "total_documents": total_docs,
                "languages": languages,
                "sources": sources,
                "sentiments": sentiments,
                "top_entities": top_entities,
                "top_concepts": top_concepts,
                "total_relationships": total_relationships,
                "relationship_types": top_relations,
            }
