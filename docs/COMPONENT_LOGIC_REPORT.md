# Component Logic Report

## Purpose

This project is a zero-cost local Retrieval-Augmented Generation demo for the AT&T, Cisco, and NVIDIA AI Grid edge AI announcement. The goal is to show the shape of a production RAG system without requiring paid APIs, cloud infrastructure, or hosted LLM calls.

The implementation keeps the production concepts visible: source ingestion, section-aware chunking, local vector-style indexing, query retrieval, grounded answer generation, source attribution, a browser UI, and an optional guarded cloud adapter path.

## Design Principles

The main design constraint was cost. The project must run locally and avoid accidental AWS charges. That led to a local-first architecture with a cloud-ready interface that is disabled by default.

The second design constraint was explainability. Because this is a portfolio and interview project, each answer shows the retrieved source chunks. That makes the demo easier to trust and easier to explain.

The third design constraint was simplicity. The project avoids large frameworks where a small standard-library or scikit-learn component is enough. This keeps the code readable and easy to run on a normal laptop.

## Data Layer

### `data/ai_grid_product.md`

This file is the knowledge base. It summarizes the AT&T, Cisco, and NVIDIA AI Grid product announcement into 13 labeled sections.

The sections are written as Markdown headings. Those headings give the parser reliable chunk boundaries, become source labels in the UI, and keep the knowledge base easy to edit.

Tradeoff: the knowledge base is manually curated, not automatically scraped. That is intentional for a stable local demo. A future version could ingest URLs directly.

## Retrieval Core

### `backend/rag_core.py`

This is the main RAG orchestration module. It defines the chunk structure, loads Markdown, retrieves relevant chunks, and creates a grounded answer.

Key responsibilities:

- `parse_markdown_sections()` reads `##` headings and turns each section into a chunk.
- `load_chunks()` loads the default product source file.
- `LocalRAG` owns retrieval and answer generation.
- `select_grounded_sentences()` chooses sentences from retrieved chunks instead of generating unsupported text.

Why this design:

- The answer stays grounded because it is assembled from source text.
- The app can cite exactly which chunks were used.
- The code avoids paid LLM calls while still demonstrating RAG flow.

Tradeoff: the answer generator is extractive, not a fluent generative LLM. This is safer and free, but less conversational than Claude, GPT, or a local LLM.

## Local Vector Index

### `backend/vector_index.py`

This module implements the local retrieval engine with scikit-learn.

The retrieval flow is:

```text
source sections
-> TF-IDF features
-> Truncated SVD dense vectors
-> normalized vectors
-> cosine nearest-neighbor search
-> hybrid lexical/vector scoring
```

Why this design:

- It runs locally with lightweight free dependencies.
- It avoids downloading sentence-transformer models.
- It approximates a vector retrieval architecture without OpenSearch or cloud embeddings.
- It blends dense similarity with lexical TF-IDF similarity, so exact product terms like `Cisco AI Grid`, `NVIDIA`, `IoT core`, and `zero trust` remain strongly ranked.

Tradeoff: TF-IDF plus SVD is not as semantically strong as modern embedding models. It is still useful as a transparent, free baseline and can later be swapped for Bedrock Titan embeddings or local sentence-transformers.

## Backend API

### `backend/server.py`

This file runs the local HTTP server using Python's standard library. It serves both the frontend files and JSON API endpoints.

Endpoints:

- `GET /api/status` returns backend mode, retrieval mode, and paid-cloud status.
- `GET /api/chunks` returns all source chunks.
- `POST /api/chat` accepts a question and returns an answer with sources.
- `POST /api/ingest` lets local mode reload Markdown source text.

Why this design:

- No FastAPI or Flask install is required.
- The app can run with `python -B backend/server.py`.
- Serving the frontend and API from one local process keeps the demo simple.

Tradeoff: the standard-library server is not meant for production traffic. A production version should use FastAPI, authentication, structured logging, and deployment hardening.

## Configuration And Safety Guard

### `backend/config.py`

This file controls local mode versus AWS mode.

Default safe settings:

```text
RAG_BACKEND=local
ENABLE_PAID_CLOUD=false
```

AWS mode requires both:

```text
RAG_BACKEND=aws
ENABLE_PAID_CLOUD=true
```

Why this design:

- It prevents accidental Bedrock or OpenSearch calls.
- It makes the cloud path explicit and intentional.
- It lets the README tell a production-readiness story without exposing the user to surprise billing.

Tradeoff: the user must deliberately configure cloud mode later. That friction is useful because cloud mode can cost money.

## Backend Factory

### `backend/rag_factory.py`

This module chooses which backend to create.

Current options:

- `local`: creates `LocalRAG`
- `aws`: creates `AwsBedrockOpenSearchRAG`, but only after the safety guard passes

Why this design:

- The rest of the app can call `rag.answer()` without knowing which backend is active.
- It creates a clean path for future production infrastructure.
- Local mode remains the default.

Tradeoff: the AWS adapter is only a skeleton right now. That is intentional until cloud usage is explicitly approved.

## Cloud Adapter Skeleton

### `backend/aws_rag.py`

This file defines the future Bedrock/OpenSearch backend.

Current behavior:

- It refuses to initialize unless `ENABLE_PAID_CLOUD=true`.
- It validates required AWS settings.
- It imports `boto3` only after the paid-cloud guard passes.
- Retrieval and generation methods are intentionally not fully implemented yet.

Why this design:

- It documents where Bedrock and OpenSearch would fit.
- It protects against accidental paid calls.
- It keeps the portfolio architecture cloud-ready without turning cloud on.

Future implementation path:

- Use Bedrock Titan embeddings for chunks and queries.
- Store vectors in OpenSearch.
- Retrieve top chunks with vector or hybrid search.
- Use Claude or Sonnet through Bedrock for grounded generation.

## Frontend UI

### `frontend/index.html`

The HTML file defines the user-facing structure: header, status badge, suggested questions, chunk pill bar, chat panel, and source panel.

Why this design:

- The first screen is the actual RAG experience, not a marketing page.
- The source panel makes retrieval visible to non-technical viewers.
- The chunk pill bar shows which product sections are being used.

### `frontend/styles.css`

The CSS creates a responsive two-column interface on desktop and a stacked layout on smaller screens.

Why this design:

- The layout supports both demo and inspection modes.
- The styling is restrained and product-oriented.
- Sources remain readable beside the conversation.

### `frontend/app.js`

The JavaScript connects the UI to the backend.

Key responsibilities:

- Loads `/api/status`
- Loads `/api/chunks`
- Sends questions to `/api/chat`
- Renders assistant answers
- Highlights retrieved source chunks
- Displays source scores and text

Why this design:

- Plain JavaScript avoids a build step.
- The UI runs immediately from the Python server.
- It keeps the project easy to clone, run, and explain.

Tradeoff: a larger product would likely use React, Next.js, or another frontend framework. For this demo, plain JavaScript is more portable.

## Notebooks

### `notebooks/01_ingest_chunk_index.ipynb`

This notebook demonstrates the ingestion and indexing workflow. It loads the Markdown product source, validates the 13 sections, and builds the local vector index.

Why this design:

- It shows the ML/backend workflow in a notebook.
- It makes chunk validation and retrieval setup easy to inspect.

### `notebooks/02_retrieve_and_answer.ipynb`

This notebook exercises the full local RAG loop. It asks test questions, retrieves chunks, generates grounded answers, and prints source sections.

Why this design:

- It provides an explainable testing surface.
- It can be extended into an evaluation notebook later.

## Dependency Files

### `requirements.txt`

This file lists the free local dependencies: `scikit-learn` and `notebook`.

Why this design:

- `scikit-learn` powers local retrieval.
- `notebook` supports the ML workflow.

### `requirements-cloud.txt`

This file lists optional cloud dependencies such as `boto3`.

Why this design:

- It separates free local dependencies from paid-cloud readiness.
- A user can run the local app without installing AWS tooling.

## Environment And Git Files

### `.env.example`

This file documents safe defaults and optional AWS settings. It shows how to configure the app without committing secrets.

### `.gitignore`

This file excludes generated files and local secrets such as Python bytecode, notebook checkpoints, `.env`, virtual environments, and `node_modules`.

## Why These Choices Fit The Project

The project was designed to balance three goals:

1. Stay free.
2. Demonstrate real RAG architecture.
3. Remain cloud-ready for Bedrock and OpenSearch.

The local implementation proves the pattern without billing risk. The adapter design shows how the same app could move toward production infrastructure later. The UI and notebooks make the work presentable to both technical and non-technical audiences.

## Potential Improvements

1. Add automated evaluation with expected source sections.
2. Add local LLM generation with Ollama or LM Studio.
3. Add URL ingestion for public source pages.
4. Complete the guarded AWS Bedrock/OpenSearch adapter.
5. Add Docker support.
6. Add unit tests for parsing, retrieval, config guards, and API responses.
7. Add a product-strategy comparison feature.
8. Add exportable chat transcripts for portfolio demos.
