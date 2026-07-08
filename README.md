# Multi Document AI Assistant


The system allows users to upload multiple PDF documents and ask questions using semantic search and Large Language Models.



## Features


- Multi PDF document ingestion
- In-memory document processing
- Text chunking
- Sentence Transformer embeddings
- FAISS vector database
- Cross Encoder reranking
- LLM based answer generation
- Source citation
- FastAPI backend
- Gradio interface



## Architecture


PDF Documents

↓

PDF Loader

↓

Text Chunking

↓

Embedding Model

↓

FAISS Vector Search

↓

Cross Encoder Reranker

↓

LLM

↓

Answer + Sources



## Technologies


- Python
- FastAPI
- Gradio
- FAISS
- HuggingFace Transformers
- Sentence Transformers
- Groq LLM



## Run


Create environment:

```bash
python -m venv venv