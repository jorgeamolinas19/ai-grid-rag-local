# AI Grid RAG Local

Zero-cost local RAG demo for the AT&T, Cisco, and NVIDIA AI Grid edge AI announcement.

This version intentionally runs in free local mode by default. It avoids paid APIs, cloud services, Bedrock, OpenSearch, and hosted LLMs unless you explicitly enable the guarded AWS adapter.

- A local vector-search baseline with `scikit-learn` TF-IDF, latent semantic analysis, and nearest neighbors
- A grounded extractive answer generator
- Jupyter notebooks for the ML/backend workflow
- A static HTML/CSS/JS UI
- A tiny Python standard-library API server
- Optional disabled AWS adapter stubs for Bedrock and OpenSearch

## Project Structure

```text
backend/
  config.py            # backend selection and paid-cloud safety guard
  rag_factory.py       # chooses local or AWS backend
  rag_core.py          # chunk loading, retrieval, grounded answer generation
  vector_index.py      # free local vector-search index
  aws_rag.py           # guarded Bedrock/OpenSearch adapter skeleton
  server.py            # local HTTP API for the UI
data/
  ai_grid_product.md   # editable 13-section product knowledge base
frontend/
  index.html           # local UI
  styles.css
  app.js
notebooks/
  01_ingest_chunk_index.ipynb
  02_retrieve_and_answer.ipynb
```

## Run The UI

From this folder:

```powershell
python backend/server.py
```

Then open:

```text
http://localhost:8000
```

## Use The Notebooks

The notebooks are the ML backend workflow:

1. `notebooks/01_ingest_chunk_index.ipynb` loads and validates the 13 product sections.
2. `notebooks/02_retrieve_and_answer.ipynb` builds the TF-IDF retriever and grounded answer loop.

If Jupyter is not installed yet, install it locally with free packages:

```powershell
python -m pip install notebook
```

## API

`GET /api/chunks`

Returns all indexed chunks and labels.

`GET /api/status`

Returns the active backend mode and whether paid cloud calls are enabled.

`POST /api/chat`

```json
{
  "query": "How does the AI Grid bring inference to the edge?",
  "top_k": 3
}
```

Returns:

```json
{
  "answer": "...",
  "sources": [
    {
      "id": "chunk-03",
      "label": "Network Driven Edge AI",
      "score": 0.42,
      "text": "..."
    }
  ]
}
```

`POST /api/ingest`

Accepts Markdown text with `## Section Name` headings and reloads the local in-memory index.

## Notes

This is a free local portfolio version of the original spec. The architecture still mirrors a production RAG system: ingestion, chunking, indexing, retrieval, answer generation, source attribution, and UI visualization.

For a deeper explanation of each component and the reasoning behind the design, see [docs/COMPONENT_LOGIC_REPORT.md](docs/COMPONENT_LOGIC_REPORT.md).

## Architecture

Local free mode:

```mermaid
flowchart LR
    A[AT&T/Cisco/NVIDIA AI Grid Markdown] --> B[Section parser]
    B --> C[13 labeled chunks]
    C --> D[LocalVectorIndex]
    D --> E[TF-IDF features]
    E --> F[Latent semantic vectors]
    F --> G[Hybrid local retrieval]
    E --> G
    H[User question] --> G
    G --> I[Top source chunks]
    I --> J[Grounded extractive answer]
    J --> K[Browser UI with citations]
```

Guarded cloud-ready mode:

```mermaid
flowchart LR
    A[AT&T/Cisco/NVIDIA AI Grid Markdown] --> B[Chunking pipeline]
    B --> C[Bedrock Titan embeddings]
    C --> D[OpenSearch vector or hybrid index]
    E[User question] --> F[Bedrock query embedding]
    F --> G[OpenSearch retrieval]
    G --> H[Retrieved source chunks]
    H --> I[Bedrock Claude or Sonnet generation]
    I --> J[Browser UI with citations]
    L{Safety guard} -->|requires RAG_BACKEND=aws| C
    L -->|requires ENABLE_PAID_CLOUD=true| F
```

## Local Retrieval Design

The local retriever uses [backend/vector_index.py](c:/Users/jorge/RAG/backend/vector_index.py). It stays free and offline:

1. Converts each section into TF-IDF features.
2. Projects those features into a dense latent semantic space with Truncated SVD.
3. Normalizes vectors.
4. Uses cosine nearest-neighbor search over the dense vectors.
5. Combines dense similarity with lexical TF-IDF similarity so exact product terms such as Cisco AI Grid, NVIDIA, IoT core, and zero trust stay strongly anchored.

This is not a full replacement for Bedrock embeddings plus OpenSearch, but it follows the same retrieval shape: chunk, embed, index, search, cite.

## Source Material

The local knowledge base is summarized from these public sources:

- AT&T: `https://about.att.com/story/2026/cisco-ai-grid-with-nvidia.html`
- NVIDIA AI Grid overview: `https://www.nvidia.com/en-us/industries/telecommunications/ai-grid/`
- NVIDIA blog: `https://blogs.nvidia.com/blog/telecom-ai-grids-inference/`
- NVIDIA AI Grid docs: `https://docs.nvidia.com/ai-grid/index.html`
- NVIDIA technical blog: `https://developer.nvidia.com/blog/building-the-ai-grid-with-nvidia-orchestrating-intelligence-everywhere/`

## Cloud-Ready Mode, Disabled By Default

The project includes a guarded AWS adapter path for Bedrock and OpenSearch, but it will not make paid cloud calls by default.

Default free settings:

```powershell
$env:RAG_BACKEND="local"
$env:ENABLE_PAID_CLOUD="false"
python backend/server.py
```

The AWS adapter requires two deliberate switches before it can even create an AWS client:

```powershell
$env:RAG_BACKEND="aws"
$env:ENABLE_PAID_CLOUD="true"
```

It also requires AWS configuration such as `AWS_REGION`, `OPENSEARCH_ENDPOINT`, and model ids. See `.env.example`.

Important: Bedrock and OpenSearch can create charges. Keep `RAG_BACKEND=local` and `ENABLE_PAID_CLOUD=false` unless you intentionally want to test paid cloud services.
