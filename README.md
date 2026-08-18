# Research RAG Pipeline

A multi-document RAG pipeline for arXiv papers. Downloads a paper's LaTeX
source, converts it to HTML via LaTeXML, parses it into text/equation/image
chunks, generates semantic descriptions for equations and images, and
indexes everything into Chroma for querying.

## Requirements

- Python 3.10+
- `latexml` / `latexmlpost` installed on your system
- Ollama running locally with the `nomic-embed-text` and `llama3.2` models pulled
- A `GEMINI_API_KEY` in `.env` (used to generate equation/image descriptions)

## Setup

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Usage

```bash
# Ingest a paper
python cli.py ingest <arxiv_id>

# Query a specific paper
python cli.py query "<question>" --paper <arxiv_id>

# Query across all ingested papers
python cli.py query "<question>"

# List ingested papers and their status
python cli.py list
```
