"""
Web Crawler and Live Knowledge Mining Engine for SentiEdge AI.

Fetches web content from any provided URL, applies Module 1 (Validation, Cleaning,
Language Detection, Tokenization) and Module 2 (NER with Davlan XLM-R, Concepts with E5,
Sentiment with Cardiff XLM-R, BGE Reranker v2 m3, Semantic Relations, Keywords), indexes into the Knowledge Base,
and produces Neo4j Cypher and interactive visual graph representations.
"""

import hashlib
import json
import re
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse, parse_qs
import subprocess

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import requests
from bs4 import BeautifulSoup

from src.data.clean import clean_text
from src.data.language_detect import detect_text_language
from src.nlp.pipeline import process_record
from src.knowledge.db import KnowledgeBaseDB
from transformers import AutoTokenizer

_tokenizer = None
_davlan_ner = None
_bge_reranker = None


def get_tokenizer():
    global _tokenizer
    if _tokenizer is None:
        try:
            _tokenizer = AutoTokenizer.from_pretrained("Davlan/xlm-roberta-base-ner-hrl")
        except Exception:
            _tokenizer = AutoTokenizer.from_pretrained("models/indic_ner_final")
    return _tokenizer


def extract_entities_davlan(text: str) -> List[Dict[str, Any]]:
    """
    Extract Named Entities using Davlan/xlm-roberta-base-ner-hrl (Multilingual NER: PER, ORG, LOC, DATE).
    Operates across Hindi, English, and Marathi.
    """
    global _davlan_ner
    if _davlan_ner is None:
        from transformers import pipeline
        _davlan_ner = pipeline(
            "ner",
            model="Davlan/xlm-roberta-base-ner-hrl",
            aggregation_strategy="simple",
        )

    # Process text in chunks up to 400 chars to avoid model length limits
    chunks = [text[i : i + 400] for i in range(0, min(len(text), 2400), 400)]
    entities = []
    seen = set()

    for chunk in chunks:
        try:
            raw_ents = _davlan_ner(chunk)
            for item in raw_ents:
                word = item.get("word", "").strip()
                group = item.get("entity_group", "ENTITY")
                score = float(item.get("score", 0.0))
                # Map standard labels
                label_map = {
                    "PER": "PERSON",
                    "ORG": "ORGANIZATION",
                    "LOC": "LOCATION",
                    "DATE": "DATE",
                }
                norm_label = label_map.get(group, group)
                if word and len(word) > 1 and word.lower() not in seen and score >= 0.40:
                    seen.add(word.lower())
                    entities.append({
                        "text": word,
                        "label": norm_label,
                        "confidence": round(score, 4),
                        "model": "Davlan/xlm-roberta-base-ner-hrl",
                    })
        except Exception as exc:
            print(f"[Warning] Davlan NER chunk error: {exc}")

    return entities


def rerank_with_bge(query: str, candidates: List[str]) -> List[Dict[str, Any]]:
    """
    Rerank candidates using BAAI/bge-reranker-v2-m3 multilingual cross-encoder.
    """
    global _bge_reranker
    if not candidates:
        return []
    try:
        if _bge_reranker is None:
            from sentence_transformers import CrossEncoder
            _bge_reranker = CrossEncoder("BAAI/bge-reranker-v2-m3")

        pairs = [[query[:256], cand] for cand in candidates]
        scores = _bge_reranker.predict(pairs)
        ranked = []
        for cand, score in zip(candidates, scores):
            ranked.append({
                "candidate": cand,
                "relevance_score": round(float(score), 4),
            })
        ranked.sort(key=lambda x: x["relevance_score"], reverse=True)
        return ranked
    except Exception as exc:
        print(f"[Warning] BGE Reranker error: {exc}")
        return [{"candidate": c, "relevance_score": 0.5} for c in candidates]


USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/124.0.0.0 Safari/537.36"
)

DEFAULT_HEADERS = {
    "User-Agent": USER_AGENT,
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,image/apng,*/*;q=0.8,application/signed-exchange;v=b3;q=0.7",
    "Accept-Language": "en-US,en;q=0.9,hi;q=0.8,mr;q=0.7",
    "Sec-Ch-Ua": '"Chromium";v="124", "Google Chrome";v="124", "Not-A.Brand";v="99"',
    "Sec-Ch-Ua-Mobile": "?0",
    "Sec-Ch-Ua-Platform": '"Windows"',
    "Sec-Fetch-Dest": "document",
    "Sec-Fetch-Mode": "navigate",
    "Sec-Fetch-Site": "none",
    "Sec-Fetch-User": "?1",
    "Upgrade-Insecure-Requests": "1",
}


class WebCrawler:
    """
    Intelligent Web Crawler designed to extract news, schemes, and policy articles
    from government portals and online media with anti-bot bypass & auto-recovery.
    """

    def __init__(self, timeout: int = 25):
        self.timeout = timeout
        self.headers = DEFAULT_HEADERS

    def fetch_url(self, url: str) -> Dict[str, Any]:
        """Fetch and extract raw HTML content, title, and cleaned text."""
        url = url.strip()
        if not re.match(r"^https?://", url, re.IGNORECASE):
            url = "https://" + url

        # 1. Government portal URL normalization (e.g. PIB PressReleaseDetail to PressReleasePage)
        if "pib.gov.in" in url and "PressReleaseDetail.aspx" in url:
            parsed = urlparse(url)
            qs = parse_qs(parsed.query)
            prid = qs.get("PRID", [""])[0]
            if prid:
                url = f"https://pib.gov.in/PressReleasePage.aspx?PRID={prid}"

        parsed = urlparse(url)
        domain = parsed.netloc.replace("www.", "")

        html = ""
        # 2. Resilient fetch with requests.Session and fallback to curl.exe
        try:
            session = requests.Session()
            try:
                response = session.get(url, headers=self.headers, timeout=(10, self.timeout), allow_redirects=True)
            except requests.exceptions.SSLError:
                # Fallback for government websites with self-signed or expired SSL chains
                import urllib3
                urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
                response = session.get(url, headers=self.headers, timeout=(10, self.timeout), allow_redirects=True, verify=False)

            response.raise_for_status()
            response.encoding = response.apparent_encoding or "utf-8"
            html = response.text
        except Exception as exc:
            # Fallback to system curl.exe (uses native HTTP/2 ALPN and -k insecure for NIC/WAF)
            try:
                cmd = ["curl.exe", "-k", "-s", "-L", "-A", USER_AGENT, url]
                res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="ignore", timeout=30)
                if res.returncode == 0 and len(res.stdout) > 200:
                    html = res.stdout
                else:
                    raise RuntimeError(f"Curl fallback failed: {res.stderr}")
            except Exception as curl_exc:
                raise RuntimeError(
                    f"Failed to fetch URL {url} via both direct session and native engine: {exc} | {curl_exc}"
                ) from exc

        soup = BeautifulSoup(html, "html.parser")

        # 3. Check for embedded release iframe (common in PIB PressReleaseDetail pages)
        iframe = soup.find("iframe")
        if iframe and iframe.get("src") and "PressReleasePage.aspx" in iframe.get("src"):
            iframe_src = iframe["src"]
            if not iframe_src.startswith("http"):
                iframe_src = f"https://pib.gov.in/{iframe_src.lstrip('/')}"
            try:
                sub_res = requests.get(iframe_src, headers=self.headers, timeout=(8, 20))
                if sub_res.status_code == 200:
                    sub_res.encoding = "utf-8"
                    soup = BeautifulSoup(sub_res.text, "html.parser")
            except Exception:
                pass

        # 4. Clean non-content elements (NOTE: preserve <form> because ASP.NET pages wrap all body content in form1)
        for tag in soup(["script", "style", "nav", "footer", "aside", "noscript", "svg"]):
            tag.decompose()

        # 5. Extract Title
        title = ""
        t_elem = (
            soup.find(id=re.compile(r"Title|Headline", re.I))
            or soup.find(class_=re.compile(r"event-heading|headline|story-title|article-title", re.I))
            or soup.find("h1")
            or soup.find("h2")
        )
        if t_elem:
            title = t_elem.get_text().strip()
        elif soup.find("meta", property="og:title"):
            title = soup.find("meta", property="og:title")["content"].strip()
        elif soup.title and soup.title.string:
            title = soup.title.string.strip()

        title = re.sub(r"[\xa0\u200b\u200c\u200d\s]+", " ", title).strip()

        # 6. Extract text paragraphs
        paragraphs = []
        article_elem = (
            soup.find("article")
            or soup.find("main")
            or soup.find("div", class_=re.compile(r"content|body|article|story|innner", re.I))
        )
        target_container = article_elem if article_elem else soup

        for p in target_container.find_all("p"):
            p_text = re.sub(r"[\xa0\u200b\u200c\u200d\s]+", " ", p.get_text()).strip()
            if len(p_text) > 25:
                paragraphs.append(p_text)

        if paragraphs:
            raw_text = "\n\n".join(paragraphs)
        else:
            raw_text = target_container.get_text(separator="\n")
            lines = [
                re.sub(r"[\xa0\u200b\u200c\u200d\s]+", " ", line).strip()
                for line in raw_text.splitlines()
                if len(line.strip()) > 30
            ]
            raw_text = "\n".join(lines)

        raw_text = re.sub(r"[ \t]+", " ", raw_text)
        raw_text = re.sub(r"\n{3,}", "\n\n", raw_text).strip()

        if len(raw_text) < 40:
            raise ValueError(f"Extracted content from {url} is too short or empty ({len(raw_text)} chars).")

        # Generate a unique reproducible record ID
        url_hash = hashlib.md5(url.encode("utf-8")).hexdigest()[:8].upper()
        doc_id = f"CRAWL_{url_hash}"

        return {
            "ID": doc_id,
            "Url": url,
            "Domain": domain,
            "Source": domain,
            "Title": title,
            "Raw_Text": raw_text,
            "Date_collected": datetime.now().strftime("%Y-%m-%d"),
        }


def crawl_and_process_url(url: str, save_to_db: bool = True) -> Dict[str, Any]:
    """
    Complete end-to-end execution:
    1. Crawls URL and extracts HTML content.
    2. Performs Module 1 (Validation, Cleaning, Language Detection, Tokenization).
    3. Performs Module 2 (NER with Davlan XLM-R, Concepts with E5, Sentiment with Cardiff, Relations, BGE Reranker).
    4. Generates Neo4j Cypher representation and interactive visual graph.
    5. Saves to Knowledge Base.
    """
    crawler = WebCrawler()
    raw = crawler.fetch_url(url)

    # -------------------------------------------------------------
    # MODULE 1: DATA INGESTION & PREPROCESSING
    # -------------------------------------------------------------
    cleaned = clean_text(raw["Raw_Text"])
    lang = detect_text_language(cleaned)
    if lang not in {"hi", "en", "mr"}:
        # Fallback to English if unknown
        lang = "en"

    tokenizer = get_tokenizer()
    tokens = tokenizer.tokenize(cleaned)

    # Create Module 1 Structured Record
    record = {
        "ID": raw["ID"],
        "Title": raw["Title"],
        "Text": cleaned,
        "Source": raw["Domain"],
        "Url": raw["Url"],
        "Category": "crawled_web_article",
        "Department": raw["Domain"],
        "Date_collected": raw["Date_collected"],
        "Detected_Language": lang,
        "Tokens": tokens,
    }

    # -------------------------------------------------------------
    # MODULE 2: AI ANALYTICS ENGINE
    # -------------------------------------------------------------
    analyzed_record = process_record(record)
    nlp_results = analyzed_record.get("nlp_results", {})

    # Extract high-precision multilingual entities using Davlan/xlm-roberta-base-ner-hrl
    davlan_entities = extract_entities_davlan(cleaned)
    if davlan_entities:
        # Merge Davlan entities with pipeline NER entities
        existing_ents = nlp_results.get("ner", {}).get("entities", [])
        existing_texts = {e.get("text", "").lower() for e in existing_ents}
        for de in davlan_entities:
            if de["text"].lower() not in existing_texts:
                existing_ents.append(de)
                existing_texts.add(de["text"].lower())
        if "ner" not in nlp_results or nlp_results["ner"] is None:
            nlp_results["ner"] = {}
        nlp_results["ner"]["entities"] = existing_ents
        nlp_results["ner"]["davlan_entities"] = davlan_entities

    # Rerank extracted keyphrases / concepts with BAAI/bge-reranker-v2-m3
    keyphrases_list = [
        kp.get("phrase", "") for kp in nlp_results.get("keyphrases", {}).get("keyphrases", []) if kp.get("phrase")
    ]
    if keyphrases_list:
        bge_ranked = rerank_with_bge(query=raw["Title"] or cleaned[:100], candidates=keyphrases_list)
        nlp_results["bge_reranked_keyphrases"] = bge_ranked

    # -------------------------------------------------------------
    # MODULE 3: KNOWLEDGE BASE STORAGE & NEO4J GRAPH GENERATION
    # -------------------------------------------------------------
    if save_to_db:
        try:
            db = KnowledgeBaseDB()
            db.insert_record(analyzed_record)
        except Exception as e:
            print(f"[Warning] Could not insert crawled record to DB: {e}")

    # Generate Neo4j Cypher Graph Script specifically for this crawled record
    safe_title = record['Title'].replace("'", "\\'")[:100]
    cypher_statements = [
        f"// Neo4j Cypher Graph Ingestion for Crawled Article: {raw['ID']}",
        f"MERGE (d:Document {{id: '{record['ID']}'}})",
        f"SET d.title = '{safe_title}',",
        f"    d.url = '{record['Url']}',",
        f"    d.source = '{record['Source']}',",
        f"    d.language = '{lang}',",
        f"    d.sentiment = '{nlp_results.get('sentiment', {}).get('sentiment', 'neutral')}',",
        f"    d.confidence = {nlp_results.get('sentiment', {}).get('confidence', 0.0)};",
    ]

    entities = nlp_results.get("ner", {}).get("entities", [])
    for ent in entities:
        e_text = ent.get("text", "").replace("'", "\\'").strip()
        e_label = ent.get("label", "ENTITY").strip()
        if e_text:
            cypher_statements.append(
                f"MERGE (e:Entity {{name: '{e_text}'}}) "
                f"SET e.type = '{e_label}' "
                f"MERGE (d)-[:CONTAINS_ENTITY]->(e);"
            )

    concepts = nlp_results.get("concepts", {}).get("concepts", [])
    for c in concepts:
        c_name = c.get("concept", "").replace("'", "\\'").strip()
        c_score = float(c.get("score", 0.0))
        if c_name:
            cypher_statements.append(
                f"MERGE (c:Concept {{name: '{c_name}'}}) "
                f"MERGE (d)-[:HAS_CONCEPT {{score: {c_score}}}]->(c);"
            )

    relationships = nlp_results.get("semantic", {}).get("relationships", [])
    for r in relationships:
        s = r.get("subject", "").replace("'", "\\'").strip()
        rel_type = r.get("relation", "RELATED_TO").upper().replace(" ", "_")
        o = r.get("object", "").replace("'", "\\'").strip()
        if s and o:
            cypher_statements.append(
                f"MERGE (s:Entity {{name: '{s}'}}) "
                f"MERGE (o:Entity {{name: '{o}'}}) "
                f"MERGE (s)-[:{rel_type}]->(o);"
            )

    # Prepare Visual Graph Nodes & Edges
    graph_nodes = [
        {
            "id": record["ID"],
            "label": record["Title"][:30] + ("..." if len(record["Title"]) > 30 else ""),
            "type": "document",
            "color": "#1E3A8A",
            "size": 25,
        }
    ]
    graph_edges = []

    for ent in entities[:15]:
        e_text = ent.get("text", "").strip()
        e_label = ent.get("label", "ENTITY")
        if e_text:
            graph_nodes.append({
                "id": e_text,
                "label": e_text,
                "type": "entity",
                "category": e_label,
                "color": "#0284C7" if "PER" in e_label else ("#7C3AED" if "ORG" in e_label else "#10B981"),
                "size": 16,
            })
            graph_edges.append({
                "source": record["ID"],
                "target": e_text,
                "label": "mentions",
            })

    for c in concepts:
        c_name = c.get("concept", "").strip()
        if c_name:
            graph_nodes.append({
                "id": c_name,
                "label": c_name,
                "type": "concept",
                "color": "#F59E0B",
                "size": 20,
            })
            graph_edges.append({
                "source": record["ID"],
                "target": c_name,
                "label": "has_concept",
            })

    for r in relationships:
        s = r.get("subject", "").strip()
        o = r.get("object", "").strip()
        rel_name = r.get("relation", "").strip()
        if s and o:
            graph_edges.append({
                "source": s,
                "target": o,
                "label": rel_name,
            })

    return {
        "status": "success",
        "module1_ingestion": {
            "id": record["ID"],
            "url": record["Url"],
            "source": record["Source"],
            "title": record["Title"],
            "language": lang,
            "raw_characters": len(raw["Raw_Text"]),
            "cleaned_characters": len(cleaned),
            "tokens_count": len(record["Tokens"]),
            "date_collected": record["Date_collected"],
            "raw_text": raw["Raw_Text"],
            "cleaned_text": cleaned,
            "tokens": record["Tokens"],
        },
        "module2_analytics": nlp_results,
        "full_record_json": analyzed_record,
        "neo4j_cypher": "\n".join(cypher_statements),
        "visual_graph": {
            "nodes": graph_nodes,
            "edges": graph_edges,
        },
    }


# Export alias for convenience
crawl_and_extract = crawl_and_process_url
