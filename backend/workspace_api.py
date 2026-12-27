import asyncio
import hashlib
import time
import re
import json
import logging
import threading
from pathlib import Path
from typing import Annotated
from uuid import UUID, uuid4

from fastapi import APIRouter, Header, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.background import BackgroundTask
from data_pipeline.pipe.document_reader import FORMATS
from pydantic import BaseModel, Field

from notebooklm.config import RAGConfig

router = APIRouter()
logger = logging.getLogger(__name__)
Workspace = Annotated[UUID, Header(alias="X-Session-ID")]
MAX_UPLOAD = 20 * 1024 * 1024
mutation_lock = threading.Lock()


class ChatRequest(BaseModel):
    query: str = Field(min_length=1, max_length=8000)
    sources: list[UUID] | None = Field(default=None, max_length=100)


def library(workspace: UUID) -> Path:
    path = RAGConfig().get_session_doc_dir(str(workspace)) / "library"
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_document(folder: Path, record: dict):
    pending = folder / "record.tmp"
    pending.write_text(json.dumps(record), encoding="utf-8")
    pending.replace(folder / "record.json")


def index_document(folder: Path, path: Path, record: dict, workspace: UUID, previous=None):
    try:
        from data_pipeline.pipe.langgraph_upload_pipeline import LangGraphUploadPipeline

        state = LangGraphUploadPipeline().run([str(path)], str(workspace))
        document_ids = state.context.get("document_ids", [])
        if not document_ids:
            raise RuntimeError("No searchable chunks were produced")
        record.update(status="indexed", source_id=document_ids[0], warnings=state.context.get("warnings", []))
    except Exception:
        logger.exception("Indexing failed for %s", record["id"])
        if previous is not None and previous["status"] == "indexed":
            record = {**previous, "attempts": record["attempts"], "last_attempt": record["version"]}
            record["warnings"] = [*previous.get("warnings", []), "Reindexing failed. The previous index is still available."]
        else:
            record.update(status="failed", error="Indexing failed. Check the file, Weaviate and the model server logs.")
    if record["status"] == "indexed":
        record.pop("error", None)
    save_document(folder, record)


@router.get("/files")
def list_files(workspace: Workspace):
    records = [json.loads(path.read_text(encoding="utf-8")) for path in library(workspace).glob("*/record.json")]
    return sorted((record for record in records if record["status"] != "deleted"), key=lambda item: item["name"].casefold())


@router.post("/upload/files", status_code=202)
async def upload(file: UploadFile, workspace: Workspace):
    name = (file.filename or "").replace("\\", "/").split("/")[-1]
    suffix = Path(name).suffix.lower()
    if suffix not in FORMATS:
        raise HTTPException(415, "Choose PDF, DOCX, XLSX, CSV, Markdown, text or a supported image.")
    payload = await file.read(MAX_UPLOAD + 1)
    if not payload:
        raise HTTPException(400, "The file is empty.")
    if len(payload) > MAX_UPLOAD:
        raise HTTPException(413, "The file exceeds 20 MiB.")
    digest = hashlib.sha256(payload).hexdigest()
    with mutation_lock:
        for existing in list_files(workspace):
            if existing.get("sha256") == digest and existing["status"] in {"indexed", "indexing"}:
                return JSONResponse(existing, status_code=200)
        identifier = str(uuid4())
        folder = library(workspace) / identifier
        folder.mkdir()
        path = folder / f"{identifier}{suffix}"
        path.write_bytes(payload)
        record = {"id": identifier, "name": name, "status": "indexing", "sha256": digest,
                  "version": 1, "original": path.name, "attempts": [path.stem]}
        save_document(folder, record)
    return JSONResponse(record, status_code=202, background=BackgroundTask(index_document, folder, path, record, workspace))


def read_document(workspace, identifier):
    folder = library(workspace) / str(identifier)
    manifest = folder / "record.json"
    if not manifest.is_file():
        raise HTTPException(404, "Document not found.")
    return folder, json.loads(manifest.read_text(encoding="utf-8"))


def delete_matches(collection, filter_):
    while True:
        result = collection.data.delete_many(where=filter_)
        if result.failed or (result.matches and not result.successful):
            raise RuntimeError("Could not remove all index entries")
        if result.matches <= result.successful:
            return


def remove_indexes(workspace, stems):
    from weaviate.classes.query import Filter
    from weaviate.util import generate_uuid5
    from notebooklm.legacy_graph_client import Neo4jGraphClient

    config = RAGConfig()
    client = config.get_weaviate_client()
    if client is None:
        raise RuntimeError("Weaviate unavailable")
    try:
        for stem in stems:
            markdown = config.get_session_dir(str(workspace)) / "Results" / "4.OCR_results" / f"{stem}.md"
            source = str(generate_uuid5(hashlib.md5(str(markdown).encode()).hexdigest()))
            for collection in (config.WEAVIATE_TEXT_CLASS, config.WEAVIATE_IMAGE_CLASS):
                if client.collections.exists(collection):
                    filter_ = Filter.by_property("session_id").equal(str(workspace)) & Filter.by_property("document_uuid").equal(source)
                    delete_matches(client.collections.get(collection), filter_)
            for collection in ("GraphRelation", "GraphEvent", "GraphEntity"):
                if client.collections.exists(collection):
                    delete_matches(client.collections.get(collection), Filter.by_property("document_id").equal(stem))
        if config.GRAPH_RAG_ENABLED:
            graph = Neo4jGraphClient(config)
            try:
                graph.driver.execute_query(
                    "MATCH (n:Entity) WHERE n.doc_id IN $documents DETACH DELETE n",
                    documents=stems,
                )
            finally:
                graph.close()
    finally:
        client.close()


@router.delete("/files/{identifier}", status_code=204)
def delete_file(identifier: UUID, workspace: Workspace):
    with mutation_lock:
        folder, record = read_document(workspace, identifier)
        if record["status"] == "deleted":
            return
        if record["status"] == "indexing":
            raise HTTPException(409, "Wait for indexing to finish.")
        record["status"] = "deleting"
        save_document(folder, record)
        try:
            remove_indexes(workspace, record.get("attempts", [record["id"]]))
        except Exception as exc:
            logger.exception("Index cleanup failed")
            raise HTTPException(503, "Index cleanup failed. The document is excluded from chat. Retry deletion.") from exc
        record["status"] = "deleted"
        save_document(folder, record)


@router.post("/files/{identifier}/reindex", status_code=202)
def reindex_file(identifier: UUID, workspace: Workspace):
    with mutation_lock:
        folder, record = read_document(workspace, identifier)
        if record["status"] not in {"indexed", "failed"}:
            raise HTTPException(409, "The document cannot be reindexed while indexing or deleting.")
        original = record.get("original", record["id"] + Path(record["name"]).suffix.lower())
        previous = {**record, "attempts": list(record.get("attempts", [record["id"]]))}
        version = max(record.get("version", 1), record.get("last_attempt", 0)) + 1
        path = folder / f"{identifier}-v{version}{Path(original).suffix}"
        path.write_bytes((folder / original).read_bytes())
        record.update(status="indexing", version=version, original=original)
        record.setdefault("attempts", [record["id"]]).append(path.stem)
        save_document(folder, record)
    return JSONResponse(record, status_code=202, background=BackgroundTask(index_document, folder, path, record, workspace, previous))


def get_answer(manager, query, workspace, source_ids, cancel, emit, retrieval_mode=None):
    started = time.perf_counter()
    pipeline = manager.acquire("rag_pipeline")
    try:
        result = pipeline.process_query(
            query=query, session_id=str(workspace), allowed_document_uuids=source_ids,
            cancellation_event=cancel, retrieval_mode=retrieval_mode,
        )
        if result.get("error"):
            raise RuntimeError(result["error"])
        return {
            "answer": result["answer"],
            "verified": result.get("verified", False),
            "cited_ids": result.get("cited_ids", []),
            "retrieval_ms": result.get("retrieval_ms"),
            "token_usage": result.get("token_usage", {}),
            "elapsed_ms": round((time.perf_counter() - started) * 1000),
            "citations": result.get("citations", []),
            "retrieval": (result.get("graph_reasoner") or {}).get("retrieval_path")
                         or (result.get("search_results") or {}).get("metadata", {}).get("search_mode"),
        }
    finally:
        manager.release("rag_pipeline")


@router.post("/chat", response_class=StreamingResponse)
async def chat(body: ChatRequest, request: Request, workspace: Workspace):
    query = body.query.strip()
    if not query:
        raise HTTPException(422, "Enter a question.")
    indexed = {item["source_id"]: item["name"] for item in list_files(workspace) if item["status"] == "indexed"}
    sources = {str(source) for source in body.sources} if body.sources is not None else set(indexed)
    if body.sources is not None and (not sources or not sources <= indexed.keys()):
        raise HTTPException(422, "Select one or more indexed documents from this workspace.")
    cancel = threading.Event()
    loop = asyncio.get_running_loop()
    events = asyncio.Queue()

    def emit(kind, value):
        loop.call_soon_threadsafe(events.put_nowait, (kind, value))

    def run():
        try:
            result = get_answer(request.app.state.model_manager, query, workspace, sources or {str(UUID(int=0))}, cancel, emit)
            current_sources = {item["source_id"] for item in list_files(workspace) if item["status"] == "indexed"}
            if sources - current_sources:
                emit("error", "The selected documents changed. Please run the question again.")
                return
            for citation in result["citations"]:
                if citation["document_uuid"] in indexed:
                    citation["source"] = indexed[citation["document_uuid"]]
            for segment in re.findall(r"\S+\s*|\s+", result["answer"]):
                emit("token", segment)
            emit("answer", result)
        except Exception:
            logger.exception("Chat workflow failed")
            emit("error", "The chat workflow failed. Check the database and model server logs.")

    async def stream():
        worker = asyncio.create_task(asyncio.to_thread(run))
        try:
            yield ": connected\n\n"
            while True:
                try:
                    kind, value = await asyncio.wait_for(events.get(), timeout=10)
                except TimeoutError:
                    yield ": working\n\n"
                    continue
                yield f"event: {kind}\ndata: {json.dumps(value)}\n\n"
                if kind in {"answer", "error"}:
                    break
        finally:
            cancel.set()
            if worker.done():
                worker.result()

    return StreamingResponse(stream(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


class EvaluationRequest(BaseModel):
    query: str = Field(min_length=1, max_length=8000)
    expected_answer: str = Field(min_length=1, max_length=4000)
    expected_sources: list[UUID] = Field(min_length=1, max_length=30)


def evaluation_scores(result, expected_answer, expected_sources):
    retrieved = list(dict.fromkeys(item["document_uuid"] for item in result["citations"] if item["chunk_id"]))
    hits = 0
    precision_sum = 0.0
    for rank, source in enumerate(retrieved, 1):
        if source in expected_sources:
            hits += 1
            precision_sum += hits / rank
    terms = lambda text: set(re.findall(r"\w+", re.sub(r"\[\d+\]", "", text).casefold()))
    answer, expected = terms(result["answer"]), terms(expected_answer)
    return {
        "faithfulness": int(result["verified"]),
        "answer_relevancy": round(2 * len(answer & expected) / max(1, len(answer) + len(expected)), 3)
                            if result["verified"] else 0,
        "context_precision": round(precision_sum / max(1, hits), 3),
        "context_recall": round(hits / len(expected_sources), 3),
    }


@router.post("/evaluate")
def evaluate(body: EvaluationRequest, request: Request, workspace: Workspace):
    sources = {item["source_id"] for item in list_files(workspace) if item["status"] == "indexed"}
    expected = {str(source) for source in body.expected_sources}
    if not expected <= sources:
        raise HTTPException(422, "Expected documents must be indexed in this workspace.")
    rows = []
    for mode in ("dense", "hybrid"):
        result = get_answer(request.app.state.model_manager, body.query, workspace, sources,
                            threading.Event(), lambda *_: None, retrieval_mode=mode)
        rows.append({"mode": mode, **evaluation_scores(result, body.expected_answer, expected), **result})
    current = {item["source_id"] for item in list_files(workspace) if item["status"] == "indexed"}
    if sources - current:
        raise HTTPException(409, "The knowledge base changed during evaluation. Run it again.")
    return rows
