#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""LangGraph 기반 업로드/인덱싱 파이프라인 (Vector-Graph Hybrid 연결 적용)"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

try:
    from langgraph.graph import StateGraph, END  # type: ignore
    from langgraph.checkpoint.memory import MemorySaver  # type: ignore
except Exception:
    StateGraph = END = MemorySaver = None  # type: ignore

from notebooklm.config import RAGConfig
from notebooklm.embedding_text import process_markdown_files
from notebooklm.graph_schema import GraphSchemaManager

from .llm_metadata_extractor import LLMMetadataExtractor
from uuid import uuid4

logger = logging.getLogger(__name__)

@dataclass
class UploadWorkflowState:
    file_names: List[str]
    session_id: Optional[str]
    plan: List[str] = field(default_factory=list)
    processed_files: List[str] = field(default_factory=list)
    metadata_files: List[str] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)
    context: Dict[str, Any] = field(default_factory=dict)
    raw_files: List[Path] = field(default_factory=list)
    doc_dir: Optional[Path] = None
    results_base: Optional[Path] = None

class LangGraphUploadPipeline:
    """OCR 이후 텍스트 인덱싱 전 과정을 LangGraph로 감싸는 파이프라인."""

    def __init__(self, config: Optional[RAGConfig] = None) -> None:
        self.config = config or RAGConfig()
        self.checkpointer = MemorySaver() if MemorySaver else None
        if StateGraph is None:
            logger.warning("LangGraph 패키지를 찾을 수 없어 업로드 워크플로우를 비활성화합니다.")
            self.workflow = None
        else:
            self.workflow = self._build_workflow()
        self.metadata_extractor = LLMMetadataExtractor(config=self.config)

    def _build_workflow(self):
        graph = StateGraph(UploadWorkflowState)

        # 1. 플래너: 작업 순서 정의
        def planner(state: UploadWorkflowState) -> UploadWorkflowState:
            if not state.plan:
                state.plan.extend([
                    "파일 경로 확인", "OCR 처리", "벡터 인덱싱(UUID 생성)", "그래프 추출 및 연결"
                ])
            return state

        # 2. 준비: 경로 해소
        def prepare_node(state: UploadWorkflowState) -> UploadWorkflowState:
            doc_dir = state.doc_dir or self._resolve_doc_dir(state.session_id)
            results_base = state.results_base or self._resolve_results_base(state.session_id)
            state.doc_dir, state.results_base = doc_dir, results_base
            
            raw_files = []
            for name in state.file_names:
                candidate = Path(name)
                if not candidate.is_absolute() and doc_dir:
                    candidate = doc_dir / name
                if candidate.exists():
                    raw_files.append(candidate)
            state.raw_files = raw_files
            return state

        # 3. 변환/레이아웃/OCR (단순화하여 연결)
        from .document_reader import FORMATS, convert

        legacy_layout = os.getenv("LEGACY_LAYOUT_PIPELINE", "false").lower() == "true"
        visual_formats = {".pdf", ".png", ".jpg", ".jpeg", ".webp"}

        def uses_legacy_layout(path):
            suffix = path.suffix.lower()
            return suffix not in FORMATS or (legacy_layout and suffix in visual_formats)

        def conversion_node(state: UploadWorkflowState) -> UploadWorkflowState:
            for raw_file in state.raw_files:
                if not uses_legacy_layout(raw_file):
                    output = state.results_base / "4.OCR_results" / f"{raw_file.stem}.md"
                    convert(raw_file, output)
                else:
                    from .run_file_processor import process_file
                    process_file(str(raw_file), skip_existing=True, resume=True, results_base=state.results_base)
            return state

        def layout_node(state: UploadWorkflowState) -> UploadWorkflowState:
            input_dir = state.results_base / "1.Converted_images"
            output_dir = state.results_base / "2.LayoutDetection"
            if input_dir.exists() and any(uses_legacy_layout(file) for file in state.raw_files):
                from .run_file_processor import run_layout_detection
                run_layout_detection(input_dir, output_dir, skip_existing=True, resume=True)
            return state

        def ocr_node(state: UploadWorkflowState) -> UploadWorkflowState:
            input_dir = state.results_base / "1.Converted_images"
            if input_dir.exists() and any(uses_legacy_layout(file) for file in state.raw_files):
                from .run_file_processor import run_ocr_processing, run_image_pipeline
                ocr_dir = state.results_base / "4.OCR_results"
                if run_ocr_processing(image_source_dir=input_dir, output_dir=ocr_dir, skip_existing=True, resume=True):
                    run_image_pipeline(results_base=state.results_base)
            return state

        def collector(state: UploadWorkflowState) -> UploadWorkflowState:
            state.processed_files = self._collect_processed_files(state)
            return state

        # 핵심 연동 노드
        def chunk_node(state: UploadWorkflowState) -> UploadWorkflowState:
            return self._run_chunk_stage(state)

        def metadata_node(state: UploadWorkflowState) -> UploadWorkflowState:
            return self._run_metadata_stage(state)

        def finalizer(state: UploadWorkflowState) -> UploadWorkflowState:
            logger.info(">>> [Pipeline] 모든 작업 완료")
            return state

        # 그래프 구조 정의
        graph.add_node("planner", planner)
        graph.add_node("prepare", prepare_node)
        graph.add_node("conversion", conversion_node)
        graph.add_node("layout", layout_node)
        graph.add_node("ocr", ocr_node)
        graph.add_node("collector", collector)
        graph.add_node("chunk", chunk_node)
        graph.add_node("metadata", metadata_node)
        graph.add_node("finalizer", finalizer)

        graph.add_edge("planner", "prepare")
        graph.add_edge("prepare", "conversion")
        graph.add_edge("conversion", "layout")
        graph.add_edge("layout", "ocr")
        graph.add_edge("ocr", "collector")
        graph.add_edge("collector", "chunk")
        graph.add_edge("chunk", "metadata")
        graph.add_edge("metadata", "finalizer")
        graph.add_edge("finalizer", END)

        graph.set_entry_point("planner")
        compiled = graph.compile(checkpointer=self.checkpointer) if self.checkpointer else graph.compile()
        logger.info("업로드 파이프라인 워크플로우 초기화 완료 (체크포인터: %s)", "MemorySaver" if self.checkpointer else "없음")
        return compiled

    def _run_chunk_stage(self, state: UploadWorkflowState) -> UploadWorkflowState:
        """벡터 DB 인덱싱 및 UUID 확정 단계"""
        if len(state.processed_files) != len(state.file_names):
            raise RuntimeError("One or more files could not be converted to Markdown.")
        state.context["document_ids"] = process_markdown_files(
            None, state.processed_files, session_id=state.session_id,
        )
        return state

    def _run_metadata_stage(self, state: UploadWorkflowState) -> UploadWorkflowState:
        if not self.config.GRAPH_RAG_ENABLED:
            return state
        document_ids = state.context["document_ids"]
        try:
            manager = GraphSchemaManager(self.config)
            try:
                manager.ensure_graph_schema()
                for processed, source_id in zip(state.processed_files, document_ids, strict=True):
                    from .graph_extraction import extract_graph
                    import json

                    path = Path(processed)
                    facts = extract_graph(self.config, path.read_text(encoding="utf-8"), path.stem, state.session_id)
                    if not facts["relations"]:
                        state.context.setdefault("warnings", []).append(
                            "The model extracted no valid graph relationships."
                        )
                    saved_path = state.results_base / "8.graph_metadata" / f"{path.stem}.graph.json"
                    saved_path.parent.mkdir(parents=True, exist_ok=True)
                    saved_path.write_text(json.dumps(facts, ensure_ascii=False), encoding="utf-8")
                    manager.ingest_metadata_file(saved_path, doc_uuid=source_id)
                    state.metadata_files.append(str(saved_path))

            finally:
                manager.close()
        except Exception:
            logger.exception("Graph indexing failed")
            state.context.setdefault("warnings", []).append(
                "Vector indexing completed. Graph indexing failed. Check the server logs."
            )
        return state

    def run(self, file_names: List[str], session_id: Optional[str] = None) -> UploadWorkflowState:
        if self.workflow is None:
            raise RuntimeError("LangGraph is required for document ingestion.")
        state = UploadWorkflowState(file_names=file_names, session_id=session_id)
        output = self.workflow.invoke(state, {"configurable": {"thread_id": str(uuid4())}})
        return UploadWorkflowState(**output)

    def _collect_processed_files(self, state: UploadWorkflowState) -> List[str]:
        ocr_dir = state.results_base / "4.OCR_results" if state.results_base else self.config.DATA_ROOT / "Results" / "4.OCR_results"
        files = []
        for f in state.file_names:
            candidate = ocr_dir / f"{Path(f).stem}.md"
            if candidate.exists(): files.append(str(candidate))
        return files

    def _resolve_doc_dir(self, session_id: Optional[str]) -> Path:
        return self.config.get_session_doc_dir(session_id) if session_id else self.config.DEFAULT_DOC_DIR

    def _resolve_results_base(self, session_id: Optional[str]) -> Path:
        root = self.config.get_session_dir(session_id) if session_id else self.config.DATA_ROOT
        base = root / "Results"
        base.mkdir(parents=True, exist_ok=True)
        return base

    def run_post_ocr_pipeline(self, file_names: List[str], session_id: Optional[str] = None) -> UploadWorkflowState:
        """
        OCR이 완료된 후, 텍스트 인덱싱(Vector)과 그래프 추출(Neo4j)만 별도로 실행하는 진입점.
        api/routes.py에서 호출됩니다.
        """
        logger.info(f">>> [Post-OCR] 텍스트 및 그래프 인덱싱 시작 (Session: {session_id})")
        
        doc_dir = self._resolve_doc_dir(session_id)
        results_base = self._resolve_results_base(session_id)
        
        # 1. 초기 상태 설정
        state = UploadWorkflowState(
            file_names=file_names,
            session_id=session_id,
            doc_dir=doc_dir,
            results_base=results_base,
        )
        
        # 2. OCR 결과 파일(.md) 수집
        state.processed_files = self._collect_processed_files(state)
        
        if not state.processed_files:
            logger.error(">>> [Post-OCR] 처리할 OCR 결과 파일이 없습니다.")
            return state

        # 3. 순차적 실행: Vector Indexing (Weaviate) -> Metadata Indexing (Neo4j)
        # 중요: 반드시 chunk_stage를 먼저 실행하여 UUID를 생성해야 합니다.
        state = self._run_chunk_stage(state)
        state = self._run_metadata_stage(state)
        
        # 4. 결과 요약 업데이트
        state.context.update({
            "processed_files": len(state.processed_files),
            "graph_files": len(state.metadata_files)
        })
        
        logger.info(">>> [Post-OCR] 파이프라인 최종 완료")
        return state
