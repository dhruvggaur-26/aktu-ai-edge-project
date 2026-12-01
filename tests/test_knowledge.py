"""Unit tests for Module 3: Knowledge Base, Search, and Graph."""

import pytest
from src.knowledge.db import KnowledgeBaseDB
from src.knowledge.search import KnowledgeSearchEngine
from src.knowledge.graph import KnowledgeGraphService


@pytest.fixture
def test_db(tmp_path):
    db_file = tmp_path / "test_kb.db"
    db = KnowledgeBaseDB(db_path=db_file)

    sample_record = {
        "ID": "TEST_001",
        "Title": "PM Kisan Scheme",
        "Text": "The Government launched PM-KISAN to support farmers.",
        "Source": "PIB",
        "Url": "https://pib.gov.in/test",
        "Language": "en",
        "Category": "scheme",
        "Department": "Agriculture",
        "Date_collected": "2026-10-15",
        "nlp_results": {
            "language": "en",
            "sentiment": {"sentiment": "positive", "confidence": 0.95},
            "ner": {
                "entities": [
                    {"text": "Government", "label": "ORGANIZATION"},
                    {"text": "PM-KISAN", "label": "SCHEME"},
                ]
            },
            "concepts": {
                "concepts": [{"concept": "Agriculture", "score": 0.88}]
            },
            "keywords": {
                "keywords": [{"keyword": "farmers", "score": 0.05}]
            },
            "semantic": {
                "relationships": [
                    {
                        "subject": "Government",
                        "relation": "launched",
                        "object": "PM-KISAN",
                        "evidence": "The Government launched PM-KISAN.",
                        "language": "en",
                    }
                ]
            },
        },
    }

    db.insert_record(sample_record)
    return db


def test_insert_and_get_document(test_db):
    doc = test_db.get_document("TEST_001")
    assert doc is not None
    assert doc["title"] == "PM Kisan Scheme"
    assert doc["sentiment"] == "positive"
    assert doc["language"] == "en"
    assert "nlp_results" in doc


def test_get_statistics(test_db):
    stats = test_db.get_statistics()
    assert stats["total_documents"] == 1
    assert stats["languages"]["en"] == 1
    assert stats["sentiments"]["positive"] == 1
    assert stats["total_relationships"] == 1


def test_search_engine(test_db):
    engine = KnowledgeSearchEngine(test_db)

    # Free text match
    res = engine.search(query="Kisan")
    assert res["total_matches"] == 1

    # Filter match
    res_lang = engine.search(language="en")
    assert res_lang["total_matches"] == 1

    # Filter non-match
    res_hi = engine.search(language="hi")
    assert res_hi["total_matches"] == 0


def test_knowledge_graph_service(test_db):
    graph = KnowledgeGraphService(test_db)
    subgraph = graph.get_relationship_subgraph()

    assert subgraph["total_nodes"] == 2
    assert subgraph["total_edges"] == 1
    assert subgraph["edges"][0]["source"] == "Government"
    assert subgraph["edges"][0]["target"] == "PM-KISAN"
    assert subgraph["edges"][0]["label"] == "launched"


def test_export_neo4j_and_rdf(test_db):
    graph = KnowledgeGraphService(test_db)
    cypher = graph.export_neo4j_cypher(limit=5)
    assert "CREATE CONSTRAINT" in cypher
    assert "MERGE (d:Document" in cypher
    assert "MERGE (s:Entity" in cypher

    rdf = graph.export_rdf_turtle(limit=5)
    assert "@prefix ex:" in rdf
    assert "a ex:Document" in rdf


def test_semantic_search_fallback(test_db):
    engine = KnowledgeSearchEngine(test_db)
    # When cache is absent or query is given, fallback works seamlessly
    res = engine.semantic_search(query="PM Kisan", limit=5)
    assert len(res) == 1
    assert res[0]["id"] == "TEST_001"


