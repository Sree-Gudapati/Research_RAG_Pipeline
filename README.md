# Research RAG Pipeline

A multi-document RAG pipeline for arXiv papers. Downloads a paper's LaTeX
source, converts it to HTML via LaTeXML, parses it into text/equation/image
chunks, generates semantic descriptions ("shadows") for equations and images,
and indexes everything into Chroma for querying — either within a single
paper or across every paper you've ingested.

## Requirements

- Python 3.10+
- `latexml` / `latexmlpost` installed on your system — see
  [PREREQUISITES.md](PREREQUISITES.md) for the full dependency chain
  (ImageMagick, the Perl `Image::Magick` binding, Ghostscript) required to
  convert PDF figures correctly
- Ollama running locally with the `nomic-embed-text` and `llama3.2` models
  pulled
- A `GEMINI_API_KEY` in `.env` (used to generate equation/image descriptions)

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

### One-shot CLI

```bash
# Ingest a paper
python cli.py ingest <arxiv_id>

# Re-ingest, overwriting any existing data for that paper
python cli.py ingest <arxiv_id> --force

# Query a specific paper
python cli.py query "<question>" --paper <arxiv_id>

# Query across all ingested papers
python cli.py query "<question>"

# List ingested papers and their status
python cli.py list
```

### Interactive CLI

```bash
./run_interactive.sh
# or: python interactive_cli.py [--debug]
```

Launches a menu-driven session for ingesting papers, listing what's been
ingested, and asking questions (optionally scoped to one paper) without
re-invoking the script each time. `--debug` enables pipeline log output,
which is suppressed by default.

## Known issue

Cross-paper queries can pull top-k chunks that are all from the same paper
even when the question spans multiple ingested papers — under investigation.
