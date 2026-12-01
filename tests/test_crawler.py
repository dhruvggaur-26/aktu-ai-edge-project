import pytest
from unittest.mock import patch, MagicMock
import requests
from src.data.crawler import WebCrawler, crawl_and_process_url


def test_webcrawler_fetch_mock():
    html_content = """
    <!DOCTYPE html>
    <html>
    <head><title>Government Solar Energy Subsidy Scheme Announced</title></head>
    <body>
        <article>
            <h1>Government Solar Energy Subsidy Scheme Announced</h1>
            <p>The Ministry of New and Renewable Energy has announced a new subsidy scheme for rooftop solar installations across India.</p>
            <p>Prime Minister Narendra Modi launched the initiative in New Delhi to encourage green energy adoption among 10 million households.</p>
        </article>
    </body>
    </html>
    """
    crawler = WebCrawler()
    with patch.object(requests.Session, "get") as mock_get:
        mock_resp = MagicMock()
        mock_resp.text = html_content
        mock_resp.apparent_encoding = "utf-8"
        mock_resp.status_code = 200
        mock_resp.raise_for_status = MagicMock()
        mock_get.return_value = mock_resp

        data = crawler.fetch_url("https://pib.gov.in/PressReleasePage.aspx?PRID=1999999")
        assert "ID" in data
        assert "Government Solar Energy Subsidy Scheme Announced" in data["Title"]
        assert "Narendra Modi" in data["Raw_Text"]
        assert data["Domain"] == "pib.gov.in"


def test_crawl_and_process_url_pipeline():
    html_content = """
    <!DOCTYPE html>
    <html>
    <head><title>PM Surya Ghar Muft Bijli Yojana Updates</title></head>
    <body>
        <article>
            <h1>PM Surya Ghar Muft Bijli Yojana Updates</h1>
            <p>Prime Minister Narendra Modi announced the rollout of PM Surya Ghar Muft Bijli Yojana in New Delhi.</p>
            <p>The Government provides financial assistance to promote solar rooftop power generation for households.</p>
        </article>
    </body>
    </html>
    """
    with patch.object(requests.Session, "get") as mock_get:
        mock_resp = MagicMock()
        mock_resp.text = html_content
        mock_resp.apparent_encoding = "utf-8"
        mock_resp.status_code = 200
        mock_resp.raise_for_status = MagicMock()
        mock_get.return_value = mock_resp

        result = crawl_and_process_url("https://pib.gov.in/test-scheme", save_to_db=False)
        assert result["status"] == "success"
        assert "module1_ingestion" in result
        assert "module2_analytics" in result
        assert "neo4j_cypher" in result
        assert "visual_graph" in result
        assert "MERGE (d:Document" in result["neo4j_cypher"]
        assert len(result["visual_graph"]["nodes"]) >= 1
