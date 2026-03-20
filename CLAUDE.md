# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

A Jupyter notebook that stores text chunks in a vector database (Chroma), visualizes how they cluster in embedding space using t-SNE + Plotly, and runs similarity searches. The educational use case compares synthetic documents about **river banks** (nature/geography) vs **financial banks** (institutions) to demonstrate semantic disambiguation in vector space — the word "bank" appears in both categories as two separate words, making the ambiguity particularly compelling.

The sole deliverable is `vector_visualizer.ipynb`.

## Setup

```bash
uv sync                          # install dependencies into .venv
```

Optional environment variables (in `.env`):
- `HF_TOKEN` — HuggingFace token (not required for default embeddings)
- `OPENAI_API_KEY` — only needed if switching to OpenAI embeddings

## Running

Open `vector_visualizer.ipynb` and run all cells. The notebook uses `all-MiniLM-L6-v2` embeddings by default, which run locally with no API key required.

## Dependencies

Managed via `uv` with `pyproject.toml`. Key packages:
- `langchain-chroma` — vector store
- `langchain-huggingface` — local embeddings via sentence-transformers
- `langchain-community`, `langchain-text-splitters` — document loading and chunking
- `tiktoken` — token counting
- `plotly` — interactive 2D/3D visualization
- `scikit-learn` — t-SNE dimensionality reduction
- Python 3.12+

## Architecture

The notebook is self-contained with a linear flow in 4 parts:
1. **Part A: Load and split** — loads `.md` files from `knowledge-base/`, tags each with `doc_type` metadata (subfolder name), splits into chunks
2. **Part B: Embed and store** — creates embeddings with HuggingFace (or OpenAI) and stores in Chroma
3. **Part C: Visualize** — reduces vectors to 2D/3D with t-SNE, renders interactive Plotly scatter plots colored by doc_type
4. **Part D: Search** — runs similarity search queries against the vector store

## Knowledge Base

Synthetic documents in `knowledge-base/`:
- `river_banks/` — 5 documents about river banks (formation, ecosystems, erosion, flood management, recreation)
- `financial_banks/` — 5 documents about financial institutions (accounts, loans, history, regulation, fintech)
