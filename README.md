# Modular Python RAG System

This project implements a modular Retrieval-Augmented Generation (RAG) pipeline that ingests PDFs, converts them into embeddings, stores them in a local FAISS vector index, retrieves the most relevant chunks for a question, and sends that grounded context to a Groq-hosted LLM.

## Project layout

```text
rag_system/
├── main.py
├── config.py
├── ingestion/
│   ├── __init__.py
│   ├── pdf_loader.py
│   └── chunker.py
├── embeddings/
│   ├── __init__.py
│   └── embedder.py
├── vectorstore/
│   ├── __init__.py
│   └── store.py
├── retrieval/
│   ├── __init__.py
│   └── retriever.py
├── llm/
│   ├── __init__.py
│   └── groq_client.py
└── pipeline/
    ├── __init__.py
    └── rag_pipeline.py
```

## Setup

1. Create and activate a virtual environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Copy the environment template and add your Groq key:

```bash
cp .env.example .env
```

4. Put your PDF files in the `documents/` folder, or override the folder path with the `PDF_FOLDER_PATH` environment variable.

## Usage

Run the project with:

```bash
python3 main.py
```

Startup behavior:

- All PDFs in `documents/` are ingested automatically.
- A local FAISS index is rebuilt from the current documents.
- An interactive RAG question loop starts immediately after ingestion.

Inside the session:

- Type any question and press Enter to get a grounded answer from Groq using retrieved document context.
- Type `exit`, `quit`, or `q` to stop the session.

You can also use the package entry point:

```bash
python3 -m rag_system.main
```

## Configuration

Defaults are defined in [rag_system/config.py](/home/storm/BTech/sem%204/Python/Project/RAG/rag_system/config.py) and can be overridden with environment variables:

- `PDF_FOLDER_PATH`
- `CHUNK_SIZE`
- `CHUNK_OVERLAP`
- `EMBEDDING_MODEL`
- `GROQ_MODEL`
- `TOP_K_RESULTS`
- `VECTORSTORE_DIR`
- `GROQ_API_KEY`

Current default Groq model:

- `llama-3.1-8b-instant`

## Anti-hallucination behavior

The system prompt instructs the model to answer strictly from retrieved context and to return `I don't know based on the provided documents.` when the answer is unsupported by the indexed PDFs.
