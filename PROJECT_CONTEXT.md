# SentiEdge AI — Project Context

## 1. Project Overview

**Project Title:** SentiEdge AI: An Intelligent Framework for AI-Driven Web Text Mining

**Institution:** Moradabad Institute of Technology  
**Department:** Computer Science and Engineering

SentiEdge AI is an AI-driven multilingual web text mining and analytics platform designed to collect, process, analyze, organize, and visualize textual information obtained from online sources.

The system focuses on multilingual textual data collected from websites, news portals, government portals, and other relevant online sources. The collected data is processed using Natural Language Processing (NLP) techniques and analyzed to identify entities, concepts, keywords, key phrases, semantic relationships, and sentiment.

The extracted information is organized into a knowledge base and presented through an interactive analytics dashboard.

---

## 2. Project Objectives

The major objectives of the project are:

- Collect multilingual textual data from websites, news portals, government portals, and other relevant online sources.
- Validate and clean collected textual data.
- Detect the language of collected text.
- Tokenize and prepare text for downstream NLP processing.
- Perform Named Entity Recognition (NER).
- Discover important concepts from textual data.
- Extract keywords and key phrases.
- Identify semantic relationships between entities and concepts.
- Perform sentiment analysis.
- Store and organize documents, entities, concepts, sentiments, and metadata.
- Provide efficient search, filtering, and information retrieval.
- Develop an interactive analytics dashboard for presenting processed information.
- Generate reports and support data export through the dashboard.

---

# 3. Official Project Modules

The project is divided into four main modules.

---

## Module 1 — Data Ingestion Module

The Data Ingestion Module is responsible for collecting and preparing multilingual textual data from different online sources such as websites, news portals, government portals, and other publicly available sources. The collected data may contain different languages, formats, and unnecessary information. Therefore, the module performs basic data validation and preprocessing to ensure that the input data is suitable for further analysis. It includes operations such as removing unwanted content, handling incomplete or duplicate data, detecting the language of the text, and tokenizing the text into smaller meaningful units. The processed data is then passed to the AI Analytics Engine for further analysis.

### Major Features:
- Collection of multilingual textual data.
- Data validation and basic quality checking.
- Removal of unwanted or duplicate content.
- Language detection.
- Text cleaning and normalization.
- Tokenization of textual data.
- Preparation of structured input for NLP processing.

### Current Data Sources
The current dataset collection includes government-related textual information from:
- Press Information Bureau (PIB)
- Prime Minister of India (PM India)
- News On AIR
- DD News
- MyScheme
- Lok Bhavan Maharashtra
- MahaSamvad

### Current Languages
- Hindi (`hi`)
- English (`en`)
- Marathi (`mr`)

### Current Dataset Structure
The raw datasets are maintained separately according to source and language:
```text
data/raw/
├── pib_raw.jsonl
├── pmindia_hindi_raw.jsonl
├── newsonair_hindi_raw.jsonl
├── ddnews_hindi_raw.jsonl
├── pib_english_raw.jsonl
├── pmindia_english_raw.jsonl
├── newsonair_english_raw.jsonl
├── myscheme_english_raw.jsonl
├── lokbhavan_marathi_raw.jsonl
├── mahasamvad_marathi_raw.jsonl
└── government_data_raw.xlsx
```

---

## Module 2 — AI Analytics Engine

The AI Analytics Engine is the core processing module of the proposed system. It applies Natural Language Processing (NLP) techniques to analyze the multilingual textual data received from the Data Ingestion Module. The module performs multiple analytical tasks to extract meaningful information from unstructured text. Named Entity Recognition (NER) is used to identify important entities such as people, organizations, locations, and other relevant entities. Concept Discovery identifies important concepts present in the text, while keyword and key phrase extraction helps identify the major topics or terms. The module also identifies semantic relationships between extracted information and performs Sentiment Analysis to determine the sentiment expressed in the text. The output of this module is structured information that can be stored and analyzed further.

### Major Features:
- Multilingual Natural Language Processing.
- Named Entity Recognition (NER).
- Concept Discovery.
- Keyword extraction.
- Key phrase extraction.
- Semantic relationship identification.
- Sentiment Analysis.
- Generation of structured analytical insights.

### Innovative Aspect:
The integration of NER, Concept Discovery, semantic relationship identification, and Sentiment Analysis within a common analytics engine allows different aspects of textual information to be analyzed together.


---

---

## Module 3: Knowledge Base Management Module

The Knowledge Base Management Module is responsible for storing and organizing the information extracted by the AI Analytics Engine. It stores processed documents along with identified entities, concepts, sentiment information, and related metadata. The module maintains relationships between entities and concepts so that the extracted information can be accessed in a structured manner. It also provides indexing and mapping mechanisms to improve information retrieval and searching. Users can search, filter, and retrieve relevant information from the stored knowledge base. This module acts as the connection between the AI analysis results and the interactive analytics dashboard.

### Major Features:
- Storage of processed documents.
- Storage of extracted entities and concepts.
- Storage of sentiment information.
- Metadata management.
- Entity relationship management.
- Concept mapping.
- Data indexing.
- Search and filtering.
- Efficient information retrieval.

### Possible Technology:
The project proposal identifies Neo4j/RDF-based knowledge representation for integrating entity, concept, and sentiment information.

---

## Module 4: Interactive Analytics Dashboard

The Interactive Analytics Dashboard provides a user-friendly interface for viewing and interacting with the information generated by the system. It presents extracted entities, concepts, multilingual statistics, sentiment results, trends, and other analytical information through interactive charts, graphs, tables, and visual elements. The dashboard will also allow users to search and filter the available information according to their requirements. Users can generate reports and export relevant analytical results for further use. The interface will be designed to be responsive so that the system can be accessed conveniently through different screen sizes.

### Major Features:
- Interactive visualization of entities.
- Concept visualization.
- Multilingual statistics.
- Sentiment trend visualization.
- Analytical charts and graphs.
- Advanced search.
- Data filtering.
- Report generation.
- Data export.

