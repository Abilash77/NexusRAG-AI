#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Neo4j GraphDB 클라이언트 — Deep Graph Traversal + 인제스트."""
from __future__ import annotations

import logging
import re
from typing import Any, Dict, List, Optional

try:
    from neo4j import GraphDatabase
except Exception as exc:
    GraphDatabase = None  # type: ignore
    _import_error = exc
else:
    _import_error = None

logger = logging.getLogger(__name__)


class Neo4jGraphClient:
    """Neo4j에 연결해 다중 hop 경로를 조회하고 그래프 데이터를 인제스트하는 클라이언트."""

    def __init__(self, config) -> None:
        if GraphDatabase is None:
            raise ImportError(
                "neo4j 드라이버를 찾을 수 없습니다. 'pip install neo4j'로 설치하세요."
            ) from _import_error

        self.uri = getattr(config, "NEO4J_URI", "bolt://127.0.0.1:7687")
        user = getattr(config, "NEO4J_USER", "")
        password = getattr(config, "NEO4J_PASSWORD", "")
        auth = (user, password) if user else None

        logger.info("Neo4jGraphClient 연결 초기화: %s", self.uri)
        self.driver = GraphDatabase.driver(self.uri, auth=auth)

    # ------------------------------------------------------------------
    # 연결 종료
    # ------------------------------------------------------------------
    def close(self) -> None:
        if hasattr(self, "driver") and self.driver:
            try:
                self.driver.close()
            except Exception:
                logger.exception("Neo4jGraphClient 종료 중 오류")

    # ------------------------------------------------------------------
    # 데이터 인제스트 (.graph.json → Neo4j)
    # ------------------------------------------------------------------
    def ingest_graph_json(self, graph_json: Dict[str, Any]) -> Dict[str, int]:
        """.graph.json 데이터를 Neo4j에 MERGE로 업서트.

        Returns:
            {"entities": N, "relations": N} — 업서트된 건수
        """
        doc_id = graph_json.get("document_id", "")
        workspace = graph_json.get("workspace")
        entities = graph_json.get("entities", [])
        relations = graph_json.get("relations", [])

        entity_rows = [
            {"id": item.get("entity_id") or item.get("name") or "Unknown",
             "name": item.get("name") or item.get("entity_id") or "Unknown",
             "type": item.get("type", ""),
             "normalized_name": item.get("normalized_name") or str(item.get("name", "")).casefold()}
            for item in entities
        ]
        relation_rows = [
            {"source": item.get("source_id") or item.get("source"),
             "target": item.get("target_id") or item.get("target"),
             "relation": item.get("relationship") or item.get("relation") or "related_to"}
            for item in relations
        ]

        def write(tx):
            tx.run(
                "UNWIND $rows AS item MERGE (e:Entity {id: item.id}) "
                "SET e.name = item.name, e.type = item.type, e.doc_id = $doc_id, "
                "e.workspace = $workspace, e.normalized_name = item.normalized_name",
                rows=entity_rows, doc_id=doc_id, workspace=workspace,
            ).consume()
            tx.run(
                "UNWIND $rows AS item "
                "MATCH (a:Entity {id: item.source, doc_id: $doc_id}), "
                "(b:Entity {id: item.target, doc_id: $doc_id}) "
                "MERGE (a)-[r:RELATED {relation: item.relation}]->(b) SET r.doc_id = $doc_id",
                rows=relation_rows, doc_id=doc_id,
            ).consume()

        with self.driver.session() as session:
            session.execute_write(write)
        if workspace:
            self.driver.execute_query(
                "MATCH (a:Entity {workspace: $workspace, doc_id: $doc_id}), "
                "(b:Entity {workspace: $workspace, normalized_name: a.normalized_name}) "
                "WHERE a.doc_id <> b.doc_id AND a.normalized_name <> '' "
                "MERGE (a)-[:SAME_ENTITY]-(b)",
                workspace=workspace, doc_id=doc_id,
            )
        return {"entities": len(entity_rows), "relations": len(relation_rows)}

    # ------------------------------------------------------------------
    # Deep Graph Traversal (≥6-hop Cypher 쿼리)
    # ------------------------------------------------------------------
    def query_paths(
        self,
        query_text: str,
        max_hops: int = 6,
        max_paths: int = 20,
        max_start_nodes: int = 10,
        allowed_doc_ids: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        """질문 텍스트의 키워드로 시작 노드를 찾고 multi-hop 경로를 탐색."""
        if not query_text:
            return []

        # 영문/숫자만 추출하여 키워드 생성 (한국어·특수문자 제거)
        ascii_only = re.sub(r'[^a-zA-Z0-9\s]', ' ', query_text)
        terms = [t.lower() for t in ascii_only.split() if len(t) >= 3]
        if not terms:
            logger.warning("Neo4j query_paths: 유효한 영문 키워드 없음 (원본: %s)", query_text[:80])
            return []

        hop_limit = max(1, min(max_hops, 6))
        cypher = f"""
        UNWIND $terms AS term
        MATCH (start:Entity)-[:RELATED]-()  
        WHERE toLower(start.name) CONTAINS term
          AND ($allowed_doc_ids IS NULL OR start.doc_id IN $allowed_doc_ids)
        WITH DISTINCT start
        LIMIT $max_start_nodes
        MATCH path = (start)-[:RELATED|SAME_ENTITY*1..{hop_limit}]-(end:Entity)
        WHERE $allowed_doc_ids IS NULL
           OR (all(n IN nodes(path) WHERE n.doc_id IN $allowed_doc_ids)
               AND all(r IN relationships(path) WHERE type(r) = 'SAME_ENTITY' OR r.doc_id IN $allowed_doc_ids))
        WITH DISTINCT nodes(path) AS ns, relationships(path) AS rs
        RETURN ns, rs
        LIMIT $max_paths
        """

        params = {
            "terms": terms,
            "allowed_doc_ids": allowed_doc_ids,
            "max_start_nodes": max(1, max_start_nodes),
            "max_paths": max(1, max_paths),
        }

        try:
            with self.driver.session() as session:
                result = session.run(cypher, params)
                paths: List[Dict[str, Any]] = []
                for record in result:
                    nodes = record["ns"]
                    rels = record["rs"]
                    paths.append({
                        "nodes": [self._normalize_node(n) for n in nodes],
                        "relations": [self._normalize_relation(r) for r in rels],
                    })
                logger.info("Neo4j deep traversal: %d 경로 발견 (terms=%s)", len(paths), terms)
                return paths
        except Exception as exc:
            logger.error("Neo4j query_paths 실패: %s", exc)
            return []

    # ------------------------------------------------------------------
    # 정규화 헬퍼
    # ------------------------------------------------------------------
    def _normalize_node(self, node) -> Dict[str, Any]:
        properties = dict(node)
        return {
            "id": properties.get("id", ""),
            "name": properties.get("name", ""),
            "type": properties.get("type", ""),
            "doc_id": properties.get("doc_id", ""),
            "labels": list(getattr(node, "labels", [])),
        }

    def _normalize_relation(self, rel) -> Dict[str, Any]:
        properties = dict(rel)
        return {
            "type": getattr(rel, "type", "RELATED"),
            "relation": properties.get("relation", ""),
            "source_name": rel.start_node.get("name", ""),
            "target_name": rel.end_node.get("name", ""),
            "id": rel.element_id,
            "doc_id": properties.get("doc_id", ""),
        }


# 하위 호환 alias (legacy_graph_ingestor 등에서 기존 이름으로 import)
LegacyGraphClient = Neo4jGraphClient

__all__ = ["Neo4jGraphClient", "LegacyGraphClient"]
