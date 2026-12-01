# SentiEdge AI: An Intelligent Framework for AI-Driven Web Text Mining

**Institution:** Moradabad Institute of Technology  
**Department:** Computer Science and Engineering  
**Affiliation:** Dr. A.P.J. Abdul Kalam Technical University (AKTU)

---

## 📌 Project Overview

**SentiEdge AI** is a multilingual web text mining, NLP analytics, and edge intelligence framework engineered to collect, analyze, organize, and visualize Indian government notices, policy announcements, press releases, and public welfare schemes.

The framework supports cross-lingual text mining across **Hindi (`hi`)**, **English (`en`)**, and **Marathi (`mr`)**, integrating deep learning transformers, edge runtime inference, an embedded knowledge base, a REST API, and an interactive analytics dashboard.

---

## 🏛️ System Architecture

```text
  [ Government Portals & Online Sources ]
   PIB | PM India | NewsOnAir | DD News | MyScheme | Lok Bhavan | MahaSamvad
                        │
                        ▼
   ┌───────────────────────────────────────────────────────────┐
   │ Module 1: Data Ingestion & Preprocessing                  │
   │ Validation ➔ Cleaning ➔ Language Detection ➔ Tokenization  │
   └────────────────────────────┬──────────────────────────────┘
                                │
                                ▼
   ┌───────────────────────────────────────────────────────────┐
   │ Module 2: Multilingual AI Analytics Engine                │
   │  • Named Entity Recognition (IndicNER / Transformer)      │
   │  • Semantic Concept Discovery (Taxonomy Embeddings)       │
   │  • Keyword Extraction (YAKE)                              │
   │  • Keyphrase Candidate Extraction & Scoring               │
   │  • Sentiment Analysis (Cardiff XLM-RoBERTa / L3Cube)      │
   │  • Semantic Relationship Extraction (SVO & SOV Grammar)   │
   └────────────────────────────┬──────────────────────────────┘
                                │
                                ▼
   ┌───────────────────────────────────────────────────────────┐
   │ Module 3: Knowledge Base & Query Engine                   │
   │  • Structured Relational & Graph Store (SQLite / Neo4j)   │
   │  • Multi-Faceted Filter & Search Engine                   │
   │  • Entity-Relationship & Concept Graph Service            │
   └────────────────────────────┬──────────────────────────────┘
                                │
                                ▼
   ┌───────────────────────────────────────────────────────────┐
   │ Module 4: Delivery & Visualization                        │
   │  • FastAPI REST Service (Microservice Endpoints)          │
   │  • Streamlit Interactive Analytics Dashboard              │
   │  • Edge Runtime Optimization (ONNX Runtime)               │
   └───────────────────────────────────────────────────────────┘
```

---

## 📂 Project Structure

```
aktu-ai-edge-project/
├── data/
│   ├── raw/                  # Multi-source raw JSONL & XLSX datasets
│   ├── processed/            # Cleaned, tokenized, and NLP-enriched JSONL records
│   ├── final/                # Curated corpus (1,202 verified records)
│   └── knowledge_base.db     # Structured SQLite Knowledge Base
├── models/
│   └── indic_ner_final/      # Checkpoint of fine-tuned Indic NER model
├── src/
│   ├── data/                 # Module 1: Scrapers, cleaners, validators, tokenizers
│   ├── nlp/                  # Module 2: NER, concepts, keywords, keyphrases, sentiment, semantic, edge
│   ├── knowledge/            # Module 3: Knowledge Base DB, search engine, graph service
│   ├── api/                  # Module 4: FastAPI REST API
│   └── dashboard/            # Module 4: Streamlit Interactive Analytics Dashboard
├── tests/                    # Comprehensive unit, regression, and integration tests
├── reports/                  # Validation reports, batch summaries, and benchmarks
├── run_dashboard.bat         # One-click Windows launcher for Dashboard
├── run_api.bat               # One-click Windows launcher for REST API
├── run_demo.py               # Root CLI demonstration script
└── requirements.txt          # Python dependencies
```

---

## 🚀 Quick Start Guide

### 1. Environment Setup
```bash
# Clone the repository
git clone <repo-url>
cd aktu-ai-edge-project

# Activate Python Virtual Environment
.venv\Scripts\activate
```

### 2. Launch Streamlit Interactive Dashboard
```bash
# Option A: Run batch script
run_dashboard.bat

# Option B: Run via Streamlit command
streamlit run src/dashboard/app.py --server.port 8501
```
Navigate to `http://localhost:8501` to access:
- **📊 Executive Analytics:** High-level metrics, portal distributions, and sentiment charts.
- **⚡ Live Multilingual AI:** Real-time text analysis on custom or sample Hindi/English/Marathi text.
- **🔍 Knowledge Explorer:** Faceted search over the 1,202 government records.
- **🕸️ Knowledge Graph:** Explore relational triplets `(Subject) ➔ [Relation] ➔ (Object)`.
- **📑 Data Export & Reports:** Instant export to CSV and JSON.

### 3. Launch FastAPI REST Service
```bash
# Option A: Run batch script
run_api.bat

# Option B: Run via Uvicorn
uvicorn src.api.main:app --host 127.0.0.1 --port 8000 --reload
```
Interactive API documentation will be available at `http://127.0.0.1:8000/docs`.

### 4. Run Live CLI Demonstration
```bash
python run_demo.py
```

### 5. Run Test Suite
```bash
pytest tests/ -v
```

---

## 📊 Dataset & Analytics Summary

- **Total Ingested Records:** 1,202 curated government articles & schemes
- **Language Breakdown:** Hindi: 506 | English: 394 | Marathi: 302
- **Official Portals:** PIB, PM India, News On AIR, DD News, MyScheme, Lok Bhavan Maharashtra, MahaSamvad
- **Extracted Relations:** 193 verified knowledge triplets (e.g., `launched`, `provides_support_to`, `implemented_by`)