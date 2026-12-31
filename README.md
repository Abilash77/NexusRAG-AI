# NexusRAG AI

Maintained by [Abilash77](https://github.com/Abilash77).

[GitHub repository](https://github.com/Abilash77/NexusRAG-AI)

## Project overview

NexusRAG AI is a browser workspace for asking questions about documents. It displays answers checked against retrieved evidence with numbered references to indexed source chunks. Conversations stay in browser storage, and a workspace ID associates the browser with its uploaded files.

## Architecture and data flow

FastAPI serves the browser workspace and the API from the same origin. The browser stores conversation history locally and sends a workspace ID with each request. The API uses that ID to locate uploaded files, indexing records and the active document versions.

### Document ingestion

```mermaid
flowchart TD
    Upload["Upload or reindex a document"] --> Queue["Save workspace record and queue indexing"]
    Queue --> Read["Parse text, tables, or OCR output"]
    Read --> Chunk["Create chunks and preserve source metadata"]
    Chunk --> Embed["Generate embeddings"]
    Embed --> Vector[("Weaviate chunks and vectors")]
    Vector --> Extract["Extract entities and relationships"]
    Extract --> GraphIndex[("Weaviate cross-references and Neo4j graph")]
    GraphIndex --> Ready["Publish active source version and indexing status"]
```

The workspace disk holds original files, indexing records and intermediate results. Extraction uses the configured chat model. Weaviate stores passages and document cross-references, while Neo4j connects normalized entity names across documents in the same workspace. The browser polls the file list for indexing status.

### Question answering

```mermaid
flowchart TD
    Ask["Question and selected source IDs"] --> Resolve["Resolve active documents in the workspace"]
    Resolve --> Plan["LangGraph routing"]
    Plan -->|Optional tool request| Tool["Execute tool and return result"]
    Plan -->|Graph routes| Graph["Weaviate cross-references or Neo4j traversal"]
    Graph --> Gate["Graph quality gate, backtracking and exploration"]
    Plan -->|Vector route| Search["Dense or hybrid chunk retrieval"]
    Gate --> Search
    Gate -. Accepted graph context .-> Draft["Generate an answer from retrieved evidence"]
    Search --> Draft
    Draft --> Verify{"Evidence supports the answer?"}
    Verify -->|Yes| Reply["Return answer with source citations"]
    Verify -->|No| Retry["Try wider retrieval once"]
    Retry --> Outcome["Return a verified answer or abstain"]
    Tool --> SSE["FastAPI SSE response"]
    Reply --> SSE
    Outcome --> SSE
```

The document search uses the active source IDs selected in the workspace. Accepted graph snippets can add context to generation. Citations resolve to retrieved text chunks and include PDF page numbers when available. The retrieval evaluation endpoint uses the same answer path to compare dense and hybrid search.

## Repository structure

```text
.
|-- backend/
|   |-- main.py                         FastAPI startup, health and frontend serving
|   |-- workspace_api.py                Uploads, versions, chat and evaluation endpoints
|   |-- config.py                       Application configuration
|   |-- services/                       Model lifecycle and RAG service integration
|   |-- utils/                          File, path and task queue helpers
|   |-- notebooklm/
|   |   |-- rag_pipeline.py             Retrieval, generation and corrective retrieval
|   |   |-- graph_reasoner.py           LangGraph question routing and graph exploration
|   |   |-- reasoner/                   Graph route, state, retrieval and quality helpers
|   |   |-- router.py                   Retriever orchestration
|   |   |-- rag_text/ and rag_image/    Search and optional reranking
|   |   |-- generator.py                Answer generation, verification and citations
|   |   |-- evaluator.py                Optional heuristic scoring and feedback metadata
|   |   |-- tools/                      Optional tool dispatch and MCP client
|   |   `-- weaviate_*.py               Weaviate indexing and access helpers
|   `-- data_pipeline/
|       |-- pipe/
|       |   |-- langgraph_upload_pipeline.py  Ingestion workflow and indexing stages
|       |   |-- document_reader.py             Text, table and OCR extraction
|       |   |-- graph_extraction.py            Entity and relationship extraction
|       |   |-- neo4j_manager.py               Graph writes and Neo4j connection
|       |   `-- main_pipe/ and image_pipe/     Legacy layout, OCR and image processing
|       `-- UVDoc/                      Vendored document unwarping tools
|-- frontend/                           Browser UI, streaming client and local history
|-- mcp_server/                         Optional HTTP tool service
|-- tests/                              Unit tests and live integration script
|-- compose.yaml                        Local Weaviate and Neo4j services
|-- render.yaml                         Render deployment blueprint
|-- .env.example                        Local configuration template
|-- requirements-local.txt              Local Python dependencies
`-- pyproject.toml                      Poetry configuration and upstream dependencies
```

The knowledge base supports upload, indexing status, source selection, reindexing, version display and deletion. Each knowledge question sends the current prompt and selected documents.

## Technology stack

Vanilla HTML, CSS and JavaScript for the workspace, FastAPI and Uvicorn for HTTP and SSE, LangGraph for ingestion and query routing, Weaviate for vector and hybrid retrieval, and Neo4j for graph traversal. Chat and embedding model services run separately. Document parsing uses PyMuPDF, python-docx and openpyxl.

## Installation and local development

Use Python 3.11 and Docker Desktop. From the repository root in PowerShell:

```powershell
python -m venv venv
.\venv\Scripts\python -m pip install -r requirements-local.txt
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
docker compose up -d
docker compose ps
.\venv\Scripts\python backend/main.py
```

Open [NexusRAG AI](http://127.0.0.1:8505/) or [API documentation](http://127.0.0.1:8505/docs). The frontend is served by FastAPI and requires no separate build or development server. Use `node --check frontend/app.js` to check JavaScript syntax.

### Databases

| Service | Local address | Configuration |
| --- | --- | --- |
| Weaviate HTTP | `http://127.0.0.1:18080` | `WEAVIATE_HOST`, `WEAVIATE_PORT` |
| Weaviate gRPC | `127.0.0.1:50051` | `WEAVIATE_GRPC_PORT` |
| Neo4j Browser | `http://127.0.0.1:7474` | Compose publishes the port on loopback |
| Neo4j Bolt | `bolt://127.0.0.1:7687` | `NEO4J_URI`, `NEO4J_USER`, `NEO4J_PASSWORD` |

Compose persists data in named volumes. A local Weaviate instance can be checked at `/v1/.well-known/ready`. The compose configuration runs local loopback instances with anonymous access. For a Neo4j instance with authentication, configure `NEO4J_AUTH` when initializing its volume and set matching client values in `.env`. Do not commit `.env`. Weaviate stores application-provided vectors, so keep the embedding model consistent for a populated collection.

### Model services

The local requirements contain API and retrieval clients. The upstream Poetry profile includes Linux/CUDA tools for model hosting and OCR. With externally managed model servers keep `SGLANG_AUTOSTART=false`; set it to `true` only when the application process has a compatible local SGLang/CUDA installation. The default upstream model layout expects two GPU devices and more memory than typical laptop GPUs provide.

| Purpose | Default endpoint | Expected API |
| --- | --- | --- |
| Generation, routing/evaluation and graph extraction | `SGLANG_GENERATOR_ENDPOINT` on port 30000 | `/health`, `/v1/chat/completions` and optional SSE streaming |
| Query and document embeddings | `SGLANG_EMBEDDING_ENDPOINT` on port 30001 | `/health`, `/v1/embeddings` |
| Reranking | `SGLANG_RERANKER_ENDPOINT` on port 30002 | `/health`, `/v1/rerank` |
| Optional refiner and query rewriter | Ports 30003 and 30004 | Follow the upstream model configuration |

Match `LLM_MODEL`, `EMBEDDING_MODEL` and `RERANKER_MODEL_NAME` to the models served at those endpoints. For example, on a compatible Linux GPU host with SGLang installed:

```bash
python -m sglang.launch_server --model-path Qwen/Qwen3-8B --port 30000
python -m sglang.launch_server --model-path Qwen/Qwen3-Embedding-4B --is-embedding --port 30001
python -m sglang.launch_server --model-path Qwen/Qwen3-Reranker-4B --is-embedding --port 30002
```

Run each server separately with GPU placement appropriate to the host. Public Qwen weights do not require an application API key. Set `HF_TOKEN` in `.env` only if you need authenticated model downloads. `GOOGLE_API_KEY` is available for upstream components that use Google; it is not required for the SGLang chat path. The existing HTTP clients expect endpoints reachable without an interactive login.

### CPU model setup on Windows

A local CPU profile can use the same HTTP endpoints with llama.cpp. Download the Windows x64 CPU release and the GGUF weights for the chat and embedding models. The tested setup used Qwen3 0.6B Q4_0 and Qwen3-Embedding 0.6B Q4_K_M. [llama.cpp releases](https://github.com/ggml-org/llama.cpp/releases), [Chat weights](https://huggingface.co/second-state/Qwen3-0.6B-GGUF), and [Embedding weights](https://huggingface.co/openmycel/Qwen3-Embedding-0.6B-GGUF)

Set these values in `.env`:

```dotenv
SGLANG_AUTOSTART=false
LLM_MODEL=Qwen/Qwen3-0.6B
EMBEDDING_MODEL=Qwen/Qwen3-Embedding-0.6B
RERANK_ENABLED=false
```

With the downloaded files in the paths below, start each command in its own PowerShell window:

```powershell
.\venv\model-runtime\bin\llama-server.exe --model venv/model-runtime/chat.gguf --host 127.0.0.1 --port 30000 --alias Qwen/Qwen3-0.6B --ctx-size 4096 --threads 4 --parallel 1 --reasoning off
.\venv\model-runtime\bin\llama-server.exe --model venv/model-runtime/embedding.gguf --host 127.0.0.1 --port 30001 --alias Qwen/Qwen3-Embedding-0.6B --embeddings --pooling last --ctx-size 2048 --threads 4 --parallel 1
```

The smaller model is suitable for a local smoke test. Entity extraction and complex reasoning may require the larger SGLang profile.

### Optional MCP tool service

Start it on loopback with `.\venv\Scripts\python -m uvicorn mcp_server.main:app --host 127.0.0.1 --port 8001`. To enable tool routing in a trusted local session, set `TOOL_CALLING_ENABLED=true`, `MCP_SERVER_ENABLED=true` and `MCP_SERVER_URL=http://127.0.0.1:8001`, then restart. The server uses the repository's HTTP tool protocol. SQL execution is a placeholder. See [MCP service documentation](mcp_server/README.md).

## Deployment

The Render Blueprint in `render.yaml` defines a web service for the workspace and API, plus private Weaviate and Neo4j services. All three use paid compute and persistent disks. The FastAPI service serves the frontend, assets and API on one HTTPS origin. Configure the Blueprint from the GitHub repository and supply the chat and embedding service values below. Render supplies `PORT` and uses `GET /health` to check process liveness.

Use a dedicated demo environment with sample documents. Workspace IDs provide document scoping and the app currently has no accounts or access controls. Keep the database services on the private network.

### Environment variables

| Variable | Render configuration |
| --- | --- |
| `HOST`, `PORT` | The Blueprint binds to `0.0.0.0` on the port assigned by Render. |
| `NEXUS_SESSIONS_ROOT` | `/var/data/sessions` on the web service disk. |
| `WEAVIATE_HOST`, `WEAVIATE_PORT`, `WEAVIATE_GRPC_PORT` | Private service hostname, HTTP port `8080` and gRPC port `50051`. |
| `NEO4J_HOST`, `NEO4J_URI` | The private service hostname gives `bolt://<host>:7687`. Set `NEO4J_URI` to override it. |
| `SGLANG_GENERATOR_ENDPOINT`, `SGLANG_EMBEDDING_ENDPOINT` | Reachable base URLs serving `/health` and the corresponding `/v1/chat/completions` or `/v1/embeddings` API. |
| `LLM_MODEL`, `EMBEDDING_MODEL` | Exact model identifiers accepted by the respective endpoints. |
| `SGLANG_AUTOSTART`, `RERANK_ENABLED` | The Blueprint disables local model boot and optional reranking. |

Use `.env.example` for local configuration. Keep service credentials in the provider's environment settings.

## Backend API

Pass a stable UUID in `X-Session-ID` on workspace requests. The browser generates this automatically.

| Method and path | Behavior |
| --- | --- |
| `GET /health` | API process liveness |
| `GET /docs` | Interactive OpenAPI documentation |
| `GET /api/v1/files` | Workspace files and their indexing status |
| `POST /api/v1/upload/files` | Accepts multipart field `file` and returns HTTP 202 with a document record |
| `POST /api/v1/files/{id}/reindex` | Reindexes the original bytes into a new version |
| `DELETE /api/v1/files/{id}` | Excludes the record and removes its vector and graph indexes across versions |
| `POST /api/v1/evaluate` | Compares dense and hybrid retrieval using a question, expected answer and expected source IDs |
| `POST /api/v1/chat` | Accepts `{"query":"?","sources":["?"]}`; optional source IDs come from `/files`. Streams `token`, then `answer` or `error` events |

## Advanced RAG

### Documents and graph indexing

Upload PDF, DOCX, XLSX, CSV, Markdown, TXT or supported images up to 20 MiB. CSV and plain-text formats use UTF-8. DOCX tables and worksheet rows are translated into searchable cells. PDF text and extracted tables retain physical page numbers. Scanned pages without a text layer and images use PyMuPDF OCR. Put the appropriate Tesseract traineddata files in a local folder, then set `TESSDATA_PREFIX` to that folder and `OCR_LANGUAGE` to the language such as `eng`. Install language data before uploading scans. Set `LEGACY_LAYOUT_PIPELINE=true` to use the original GPU-backed layout and image pipeline for PDF and image uploads when its dependencies are installed. [Tesseract language data](https://github.com/tesseract-ocr/tessdata_fast)

A workspace-level content digest rejects duplicate uploads. Uploads index independently of other documents. Reindexing assigns a new source ID and retains the original upload and version history. The current source allowlist excludes old versions. Deletion removes active and historical indexes, with a retryable status if cleanup fails. Original uploads and historical chat messages remain on disk or in the browser. Workspace IDs provide local scoping.

The ingestion LangGraph asks the configured generation model to extract relationship JSON and checks that endpoint names are present in document text. The workflow writes document-scoped entities and relationships to both graph stores. Neo4j joins matching normalized entity names across documents within the same workspace. This is exact-name resolution with basic normalization. Aliases and ambiguous names can require review.

### Retrieval, verification and evaluation

Set `HYBRID_RETRIEVAL` to choose BM25 plus dense retrieval with Weaviate ranked reciprocal fusion or dense-only retrieval. `HYBRID_ALPHA` controls the vector weight. Long or compound questions can also be decomposed into separate searches. `QUERY_REWRITE_ENABLED=true` opts into the existing model-based rewrite endpoint. `RERANK_ENABLED=true` enables the existing reranker when its endpoint is available. Routes still use the LangGraph hop classifier, graph quality gate, backtracking, and Graph-of-Thought. Graph snippets can help generation, with source text used for citations.

Before publishing document answers, the app finds supporting chunks, checks lexical and numeric coverage, and asks the model to verify the answer against the selected excerpts. Insufficient support triggers one wider retrieval attempt and then an explicit abstention if verification still fails. The published answer passes through the existing stream interface after verification. A small local model can reject supported paraphrases and can misjudge entailment. This is a conservative evidence check, with human verification still needed for critical use.

The **Retrieval evaluation** panel compares dense and hybrid modes using a question, a reference answer and expected source documents. It reports binary faithfulness based on the verifier, reference-answer token overlap as the relevancy proxy, ranked context precision, document-level context recall, vector retrieval latency, and token usage reported by the answer and verification model. These are local reference-based metrics. Timings and token totals omit graph and routing model calls.

## Tests

Install `pytest` into the same environment and run `.\venv\Scripts\python -m pytest -q`. For the live two-document workflow, start the databases, model endpoints and backend, then run `.\venv\Scripts\python tests/phase2_live.py`. The script creates an isolated workspace and removes its document indexes on success. The upstream fixture scripts require their original sample inputs.

## Limitations

- The workspace ID scopes documents without providing account authentication.
- LangGraph checkpoints remain in process memory. Restarting during indexing can leave an incomplete job. Browser conversation history is stored locally and the browser storage limit applies.
- The report under Retrieval results describes evidence passed to the model. Graph summaries can lack exact page-level provenance.
- The vector route delegates search to the existing text/image retrievers. The graph quality gate evaluates graph paths.
- OCR runs on image-only pages. Mixed pages with a partial text layer may need preprocessing. PDF table detection depends on the document layout. DOCX and XLSX have no physical page numbers in this ingestion path. The upstream vision/audio scripts and UVDoc benchmarks retain their own platform requirements.

## Acknowledgements and licence

NexusRAG AI is adapted from [LangGraph-Agentic-GraphRAG by HNEXTITS](https://github.com/hnextits/LangGraph-Agentic-GraphRAG). Copyright and attribution remain in the repository. The upstream project is dual-licensed under the [MIT License](LICENSE) or [Apache License 2.0](LICENSE-APACHE). Vendored UVDoc materials retain their [own licence](backend/data_pipeline/UVDoc/LICENSE).

## Citation

If you use this project in your research, please cite the following:

### SGLang
```bibtex
@misc{zheng2023sglang,
  title={SGLang: Efficient Execution of Structured Language Model Programs},
  author={Lianmin Zheng and Liangsheng Yin and Zhiqiang Xie and Jeff Huang and Chuyue Sun and Cody Hao Yu and Shiyi Cao and Christos Kozyrakis and Ion Stoica and Joseph E. Gonzalez and Clark Barrett and Ying Sheng},
  year={2023},
  url={https://github.com/sgl-project/sglang}
}
```

### LangGraph
```bibtex
@software{langgraph2024,
  title={LangGraph: A Framework for Building Stateful Multi-Actor Applications},
  author={LangChain AI},
  year={2024},
  url={https://github.com/langchain-ai/langgraph}
}
```

### Weaviate
```bibtex
@software{weaviate2024,
  title={Weaviate: An Open-Source Vector Database},
  author={Weaviate B.V.},
  year={2024},
  url={https://github.com/weaviate/weaviate}
}
```

### Neo4j
```bibtex
@software{neo4j2024,
  title={Neo4j: The Graph Database Platform},
  author={Neo4j, Inc.},
  year={2024},
  url={https://github.com/neo4j/neo4j}
}
```

### OCRFlux
```bibtex
@software{ocrflux2024,
  title={OCRFlux: Vision-Language Model for OCR},
  author={ChatDOC},
  year={2024},
  url={https://huggingface.co/ChatDOC/OCRFlux-3B}
}
```
