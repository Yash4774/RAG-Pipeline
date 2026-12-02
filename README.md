# 🔍 Retrieval-Augmented Generation (RAG) Pipeline

<p align="center">
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white"/>
  <img src="https://img.shields.io/badge/LangChain-1C3C3C?style=for-the-badge&logo=chainlink&logoColor=white"/>
  <img src="https://img.shields.io/badge/ChromaDB-FF6F00?style=for-the-badge&logoColor=white"/>
  <img src="https://img.shields.io/badge/Sentence_Transformers-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black"/>
  <img src="https://img.shields.io/badge/Groq-F55036?style=for-the-badge&logoColor=white"/>
  <img src="https://img.shields.io/badge/OpenAI-412991?style=for-the-badge&logo=openai&logoColor=white"/>
  <img src="https://img.shields.io/badge/Jupyter-F37626?style=for-the-badge&logo=jupyter&logoColor=white"/>
  <img src="https://img.shields.io/badge/Scikit--Learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white"/>
</p>

An implementation of a **Retrieval-Augmented Generation (RAG)** pipeline that combines semantic search, vector databases, document embeddings, and Large Language Models (LLMs) to generate context-aware responses from research documents.

The project demonstrates how external knowledge can be retrieved from documents and integrated into LLM-based question answering.

## 📌 Overview

This project implements an end-to-end RAG architecture consisting of two major components:

- **Ingestion Pipeline:** Loads PDF documents, splits them into smaller chunks, generates vector embeddings, and stores them in a persistent vector database.
- **Retrieval Pipeline:** Converts user queries into embeddings, performs semantic similarity search, retrieves relevant document chunks, and uses an LLM to generate responses.

The primary objective is to reduce dependence on an LLM's internal knowledge by providing relevant external context during response generation.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| LangChain | Document processing and RAG pipeline components |
| PyPDF | PDF document loading and extraction |
| RecursiveCharacterTextSplitter | Document chunking |
| Sentence Transformers | Generating semantic embeddings |
| all-MiniLM-L6-v2 | Embedding model |
| ChromaDB | Persistent vector storage |
| Scikit-learn | Cosine similarity concepts |
| Groq API | LLM integration |
| OpenRouter API | Accessing multiple LLMs |
| OpenAI Python SDK | LLM API communication |
| Jupyter Notebook | Development and experimentation |

## 📚 Research Papers & Documents Used

The retrieval pipeline uses the following research papers as its knowledge sources:

### 1. Attention Is All You Need
**Authors:** Ashish Vaswani et al. (2017)

This research paper introduces the Transformer architecture, which replaces recurrence and convolution with attention mechanisms.

Key concepts covered:
- Transformer Architecture
- Self-Attention Mechanism
- Scaled Dot-Product Attention
- Multi-Head Attention
- Positional Encoding
- Encoder-Decoder Architecture
- Masked Multi-Head Attention

### 2. Retrieval-Augmented Generation for Large Language Models: A Survey

This research paper provides an overview of Retrieval-Augmented Generation and its applications in Large Language Models.

Key concepts:
- RAG Architecture
- Knowledge Retrieval
- Document Indexing
- Dense Retrieval
- Retrieval-Augmented Generation
- RAG Frameworks
- Challenges and Future Directions

These documents serve as the knowledge base for retrieving relevant information and answering user queries.

## ⚙️ RAG Pipeline Architecture

The project follows this workflow:

```text
           PDF DOCUMENTS
                 |
                 v
        Document Loading
                 |
                 v
          Text Extraction
                 |
                 v
          Document Chunking
          (500 characters)
          (50 overlap)
                 |
                 v
         Text Embeddings
       (all-MiniLM-L6-v2)
                 |
                 v
            ChromaDB
          Vector Storage
                 |
                 |
          USER QUERY
                 |
                 v
          Query Embedding
                 |
                 v
        Semantic Retrieval
                 |
                 v
       Relevant Documents
                 |
                 v
       Context + User Query
                 |
                 v
           LLM Integration
                 |
                 v
          Generated Answer
```

## 🔄 Implementation Details

### 1. Document Ingestion
- Loads PDF documents using LangChain's PyPDFLoader.
- Extracts text and document metadata.
- Supports processing multiple PDF documents from a directory.

### 2. Document Chunking
Uses `RecursiveCharacterTextSplitter` to divide documents into manageable chunks.

Configuration:
- Chunk Size: 500
- Chunk Overlap: 50

### 3. Embedding Generation
Uses the Sentence Transformers model:

`all-MiniLM-L6-v2`

Each document chunk is converted into a dense vector representation to capture its semantic meaning.

### 4. Vector Database
Uses ChromaDB as a persistent vector database.

Stored information includes:
- Unique document IDs
- Document embeddings
- Original document content
- Document metadata

### 5. Semantic Retrieval
The retrieval component:
- Converts the user query into an embedding.
- Searches ChromaDB for the most relevant document chunks.
- Retrieves the Top-K results.
- Uses similarity scores to filter relevant documents.

### 6. LLM Integration
The pipeline explores multiple LLM integrations:

- Groq API – GPT-OSS-120B
- OpenRouter – Claude 3 Haiku
- OpenRouter – OpenAI GPT-5.4 Mini

Retrieved document context is intended to be combined with the user's query to generate context-aware responses.

## 📂 Project Structure

```text
RAG-Pipeline/
│
├── data/
│   ├── pdfs/
│   │   ├── attention_is_all_you_need.pdf
│   │   └── rag_survey.pdf
│   │
│   └── vector_store/
│
├── RAG_Pipeline.ipynb
│
└── README.md
```

*The structure above represents the recommended organization of the project.*

## 📦 Installation

Clone the repository:

```bash
git clone https://github.com/your-username/RAG-Pipeline.git

cd RAG-Pipeline
```

Install the required dependencies:

```bash
pip install langchain langchain-core langchain-community
pip install pypdf pymupdf
pip install sentence-transformers chromadb
pip install langchain-text-splitters
pip install scikit-learn
pip install langchain-groq
pip install openai
```

## 🔑 API Configuration

The project supports external LLM APIs.

Configure your API keys using environment variables rather than hardcoding credentials.

```python
import os

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
```

## 🚀 Example Queries

The retrieval pipeline can answer questions related to the uploaded research documents.

Examples:

- What is the Encoder and Decoder architecture?
- What is Scaled Dot-Product Attention?
- Why is Self-Attention used?
- What is Masked Multi-Head Attention?
- What is Retrieval-Augmented Generation?
- How does a RAG pipeline work?

## 🎯 Project Objectives

- Understand the fundamentals of Retrieval-Augmented Generation.
- Implement document ingestion and preprocessing.
- Generate semantic embeddings using Sentence Transformers.
- Store and retrieve document vectors using ChromaDB.
- Implement semantic similarity-based retrieval.
- Integrate external Large Language Models.
- Explore how RAG improves knowledge-grounded question answering.



## 📖 References

1. Vaswani, A. et al. (2017). **Attention Is All You Need.**
2. **Retrieval-Augmented Generation for Large Language Models: A Survey.**

---

⭐ If you find this project interesting, consider giving the repository a star!
