"""FastAPI REST Service for SentiEdge AI."""

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

# Ensure project root is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.knowledge.db import KnowledgeBaseDB
from src.knowledge.search import KnowledgeSearchEngine
from src.knowledge.graph import KnowledgeGraphService
from src.nlp.pipeline import process_record

app = FastAPI(
    title="SentiEdge AI — REST API",
    description="Multilingual Text Mining & Knowledge Base API for Indian Government Portals",
    version="1.0.0",
)

# Enable CORS for frontend flexibility
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Database and services
db = KnowledgeBaseDB()
search_engine = KnowledgeSearchEngine(db)
graph_service = KnowledgeGraphService(db)


class AnalyzeRequest(BaseModel):
    text: str = Field(..., description="Text to analyze in Hindi, English, or Marathi")
    language: str = Field("hi", description="Language code: 'hi', 'en', or 'mr'")
    title: Optional[str] = Field("", description="Optional title of the text")
    source: Optional[str] = Field("User Input", description="Source identifier")


class CrawlRequest(BaseModel):
    url: str = Field(..., description="Website or article URL to crawl and process")
    save_to_db: Optional[bool] = Field(True, description="Whether to index into knowledge base")


@app.get("/")
def read_root():
    return {
        "project": "SentiEdge AI",
        "description": "An Intelligent Framework for AI-Driven Web Text Mining",
        "institution": "Moradabad Institute of Technology (AKTU)",
        "version": "1.0.0",
        "endpoints": [
            "/api/v1/statistics",
            "/api/v1/documents",
            "/api/v1/documents/{doc_id}",
            "/api/v1/analyze",
            "/api/v1/crawl",
            "/api/v1/graph/relationships",
            "/api/v1/graph/concept-entities",
            "/api/v1/export/neo4j",
            "/api/v1/export/rdf",
        ],
    }


@app.get("/api/v1/statistics")
def get_statistics():
    """Retrieve overall analytics and metrics on the processed knowledge base."""
    return db.get_statistics()


@app.get("/api/v1/documents")
def search_documents(
    query: Optional[str] = Query(None, description="Free text keyword search"),
    language: Optional[str] = Query(None, description="Filter by language ('en', 'hi', 'mr')"),
    source: Optional[str] = Query(None, description="Filter by portal source"),
    sentiment: Optional[str] = Query(None, description="Filter by sentiment ('positive', 'neutral', 'negative')"),
    concept: Optional[str] = Query(None, description="Filter by concept name"),
    entity: Optional[str] = Query(None, description="Filter by entity name"),
    limit: int = Query(25, ge=1, le=100),
    offset: int = Query(0, ge=0),
):
    """Search and filter government documents with multi-faceted criteria."""
    return search_engine.search(
        query=query,
        language=language,
        source=source,
        sentiment=sentiment,
        concept=concept,
        entity=entity,
        limit=limit,
        offset=offset,
    )


@app.get("/api/v1/search/semantic")
def semantic_search_documents(
    query: str = Query(..., description="Natural language semantic search query in English, Hindi, or Marathi"),
    language: Optional[str] = Query(None, description="Optional language filter ('en', 'hi', 'mr')"),
    limit: int = Query(15, ge=1, le=50),
):
    """
    Perform dense cross-lingual vector search using multilingual E5 embeddings.
    Retrieves semantically relevant government records even across languages.
    """
    return search_engine.semantic_search(
        query=query,
        limit=limit,
        language=language,
    )


@app.get("/api/v1/documents/{doc_id}")
def get_document(doc_id: str):
    """Retrieve complete metadata and NLP results for a specific document."""
    doc = db.get_document(doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found")
    return doc


@app.post("/api/v1/analyze")
def analyze_text(request: AnalyzeRequest):
    """
    Perform on-demand, end-to-end NLP analysis (NER, concepts, keywords, 
    keyphrases, sentiment, semantic relations) on arbitrary text.
    """
    record = {
        "ID": "LIVE_REQ",
        "Title": request.title,
        "Text": request.text,
        "Language": request.language,
        "Source": request.source,
    }
    try:
        result = process_record(record)
        return result
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/v1/crawl")
def crawl_url(request: CrawlRequest):
    """
    Crawl a live webpage, extract content into structured JSON (Module 1),
    execute NLP Analytics (Module 2: Multilingual NER with Davlan XLM-R,
    Concepts with E5, Sentiment with Cardiff, Relations, Keywords, BGE Reranker),
    store in Knowledge Base (Module 3), and return structured record with Neo4j Cypher and Graph visual data.
    """
    try:
        from src.data.crawler import crawl_and_process_url
        result = crawl_and_process_url(request.url, save_to_db=request.save_to_db)
        return result
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/v1/graph/relationships")
def get_relationships_graph(
    relation: Optional[str] = Query(None, description="Filter by relation type"),
    entity: Optional[str] = Query(None, description="Filter by entity"),
    limit: int = Query(100, ge=1, le=300),
):
    """Retrieve knowledge graph nodes and edges for semantic relationships."""
    return graph_service.get_relationship_subgraph(
        relation_type=relation,
        entity_filter=entity,
        limit=limit,
    )


@app.get("/api/v1/graph/concept-entities")
def get_concept_entity_graph(
    top_concepts: int = Query(5, ge=1, le=15),
    top_entities: int = Query(25, ge=5, le=100),
):
    """Retrieve bipartite knowledge graph linking high-level concepts to key entities."""
    return graph_service.get_concept_entity_graph(
        top_n_concepts=top_concepts,
        top_n_entities=top_entities,
    )


@app.get("/api/v1/export/neo4j")
def export_neo4j(limit: int = Query(100, ge=10, le=500)):
    """Export Knowledge Base into an executable Neo4j Cypher ingestion script."""
    cypher_script = graph_service.export_neo4j_cypher(limit=limit)
    return {"format": "cypher", "limit": limit, "cypher_script": cypher_script}


@app.get("/api/v1/export/rdf")
def export_rdf(limit: int = Query(100, ge=10, le=500)):
    """Export Knowledge Base into W3C RDF Turtle format."""
    rdf_turtle = graph_service.export_rdf_turtle(limit=limit)
    return {"format": "rdf-turtle", "limit": limit, "rdf_content": rdf_turtle}

