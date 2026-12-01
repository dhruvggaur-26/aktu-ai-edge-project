# Architecture & Engineering Decisions — SentiEdge AI

This document logs key architectural and technical decisions made during the design and development of SentiEdge AI.

---

## 1. Multilingual Support: Hindi, English, and Marathi
- **Decision:** Support Hindi (`hi`), English (`en`), and Marathi (`mr`).
- **Rationale:** Indian government portals and state administration releases (e.g., PIB, PM India, Lok Bhavan Maharashtra, MahaSamvad) communicate primarily in these three languages. Supporting them provides rich cross-lingual mining capabilities.

---

## 2. Named Entity Recognition (NER)
- **Decision:** Use a locally fine-tuned checkpoint (`models/indic_ner_final`) based on IndicNER with fallback support for standard entities (`PERSON`, `ORGANIZATION`, `LOCATION`).
- **Rationale:** Standard models underperform on Indian names and administrative entities. The localized model achieves superior extraction accuracy across Devanagari and Roman scripts.

---

## 3. Multilingual Sentiment Analysis
- **Decision:** Utilize `cardiffnlp/twitter-xlm-roberta-base-sentiment` for English and Hindi, and `l3cube-pune/marathi-sentiment-md` for Marathi.
- **Rationale:** XLM-RoBERTa handles cross-lingual representation effectively for English and Hindi, while the dedicated L3Cube model is purpose-trained on Marathi syntax and morphology.

---

## 4. Semantic Relationship Extraction (SOV & SVO Grammar Support)
- **Decision:** Support both SVO (Subject-Verb-Object) for English and SOV (Subject-Object-Verb) for Hindi and Marathi.
- **Rationale:** In Hindi and Marathi, subjects and objects routinely precede the verb phrase (e.g., *"सरकार ने योजना शुरू की"*). Assuming verbs separate subject and object fails for Indo-Aryan syntax. The extraction engine supports both syntactic topologies.

---

## 5. Knowledge Base Architecture (Module 3)
- **Decision:** Implement an embedded, serverless SQLite relational engine with structured indexing on documents, entities, concepts, keywords, and relationship triples.
- **Rationale:** Eliminates heavy external server dependencies for standalone and edge environments while providing sub-millisecond query performance, multi-faceted filtering, and easy export to graph databases like Neo4j.

---

## 6. Interactive Visualization & Delivery (Module 4)
- **Decision:** Dual-layer delivery via a high-performance **FastAPI REST API** and a modern, responsive **Streamlit Dashboard**.
- **Rationale:** FastAPI provides programmatic integration, external API clients, and batch querying, while Streamlit delivers an accessible graphical interface for non-technical stakeholders, policy researchers, and academic evaluators.

---

## 7. Edge Optimization (ONNX Runtime)
- **Decision:** Integrate ONNX Runtime via `src/nlp/edge_engine.py` for edge inference.
- **Rationale:** Aligning with the project's "Edge AI" mandate, ONNX Runtime allows deploying transformer inference on edge CPUs with graph constant-folding and multi-threaded CPU execution providers.
