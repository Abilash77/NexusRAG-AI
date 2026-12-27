from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from config import APP_CONFIG, RAGConfig
from logging_config import configure_logging
from notebooklm.sglang_server_manager import sglang_manager
from services.model_manager import LazyModelManager
from services.rag_service import build_rag_pipeline, cleanup_rag_pipeline
from workspace_api import router

configure_logging()
FRONTEND = Path(__file__).resolve().parent.parent / "frontend"


@asynccontextmanager
async def lifespan(app: FastAPI):
    config = RAGConfig()
    for name, model in (
        ("generator", config.LLM_MODEL),
        ("embedding", config.EMBEDDING_MODEL),
        ("reranker", config.RERANKER_MODEL_NAME),
        ("refiner", config.REFINER_MODEL),
        ("query_rewriter", config.QUERY_REWRITE_MODEL_NAME),
    ):
        prefix = f"SGLANG_{name.upper()}"
        args = ["--trust-remote-code"]
        if name in {"embedding", "reranker"}:
            args.append("--is-embedding")
        if name == "reranker":
            args.append("--disable-cuda-graph")
        sglang_manager.register_server(
            name=name, model_path=model, port=getattr(config, f"{prefix}_PORT"),
            device=getattr(config, f"{prefix}_DEVICE"), extra_args=args,
            idle_timeout=config.SGLANG_IDLE_TIMEOUT,
            mem_fraction=getattr(config, f"{prefix}_MEM_FRACTION"),
        )

    manager = LazyModelManager()
    manager.register("rag_pipeline", build_rag_pipeline, cleanup_rag_pipeline, idle_timeout=60)
    app.state.model_manager = manager
    try:
        yield
    finally:
        manager.shutdown_all()
        sglang_manager.shutdown_all()


app = FastAPI(title="NexusRAG AI", description="Local document retrieval and question answering.", lifespan=lifespan)
app.include_router(router, prefix="/api/v1")
app.mount("/assets", StaticFiles(directory=FRONTEND), name="assets")


@app.get("/", include_in_schema=False)
def workspace():
    return FileResponse(FRONTEND / "index.html")


@app.get("/health")
def health():
    return {"status": "ok"}


if __name__ == "__main__":
    uvicorn.run(app, host=APP_CONFIG.host, port=APP_CONFIG.port)
