"""Unit tests for FastAPI REST API endpoints."""

from fastapi.testclient import TestClient
from src.api.main import app

client = TestClient(app)


def test_read_root():
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert data["project"] == "SentiEdge AI"
    assert "endpoints" in data


def test_get_statistics():
    response = client.get("/api/v1/statistics")
    assert response.status_code == 200
    data = response.json()
    assert "total_documents" in data
    assert data["total_documents"] >= 1


def test_search_documents():
    response = client.get("/api/v1/documents?limit=5")
    assert response.status_code == 200
    data = response.json()
    assert "records" in data
    assert "total_matches" in data
    assert len(data["records"]) <= 5


def test_semantic_search_endpoint():
    response = client.get("/api/v1/search/semantic?query=farmer%20welfare&limit=3")
    assert response.status_code == 200
    data = response.json()
    assert isinstance(data, list)
    assert len(data) <= 3



def test_get_relationships_graph():
    response = client.get("/api/v1/graph/relationships?limit=10")
    assert response.status_code == 200
    data = response.json()
    assert "nodes" in data
    assert "edges" in data


def test_export_neo4j_endpoint():
    response = client.get("/api/v1/export/neo4j?limit=10")
    assert response.status_code == 200
    data = response.json()
    assert data["format"] == "cypher"
    assert "MERGE" in data["cypher_script"]


def test_export_rdf_endpoint():
    response = client.get("/api/v1/export/rdf?limit=10")
    assert response.status_code == 200
    data = response.json()
    assert data["format"] == "rdf-turtle"
    assert "@prefix" in data["rdf_content"]


def test_crawl_endpoint_mock(monkeypatch):
    def mock_crawl(url, save_to_db=True):
        return {
            "status": "success",
            "module1_ingestion": {"id": "TEST_001", "url": url, "language": "en"},
            "module2_analytics": {"ner": {"entities": []}},
            "neo4j_cypher": "MERGE (d:Document {id: 'TEST_001'});",
            "visual_graph": {"nodes": [], "edges": []},
        }

    import src.data.crawler
    monkeypatch.setattr(src.data.crawler, "crawl_and_process_url", mock_crawl)

    response = client.post("/api/v1/crawl", json={"url": "https://pib.gov.in/test", "save_to_db": False})
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "success"
    assert "neo4j_cypher" in data

