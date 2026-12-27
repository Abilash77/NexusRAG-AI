"""Extract document-scoped graph facts using the configured local model."""
import json
import re
import unicodedata
from uuid import NAMESPACE_URL, uuid5

import requests


def canonical(name):
    words = re.findall(r"\w+", unicodedata.normalize("NFKC", name).casefold())
    if words and words[0] in {"the", "a", "an"}:
        words = words[1:]
    return " ".join(words)


def extract_graph(config, text, document_id, workspace):
    entities = {}
    relations = {}
    prompt = (
        'Extract explicit relationships from the document. Return JSON only. '
        'Use exact names from the text in "source" and "target". '
        'Use a short verb phrase in "relation". '
        'Example result for "Ada leads Team Blue": '
        '{"relationships":[{"source":"Ada","relation":"leads","target":"Team Blue"}]}. '
        'Use an empty relationships list when the text contains no relationships.'
    )
    chunks = []
    text = re.sub(r"<!-- nexus-page:\d+ -->", "", text)
    for paragraph in re.split(r"\n\s*\n", text):
        if len(paragraph) <= 500:
            chunks.extend(sentence.strip() for sentence in re.split(r"(?<=[.!?])\s+", paragraph) if sentence.strip())
        else:
            for start in range(0, len(paragraph), 1800):
                chunks.append(paragraph[max(0, start - 150): start + 1800])
    for chunk in chunks:
        reply = requests.post(
            config.GRAPH_EXTRACTOR_ENDPOINT.rstrip("/") + "/v1/chat/completions",
            json={"model": config.GRAPH_EXTRACTOR_MODEL, "temperature": 0, "max_tokens": 600,
                  "chat_template_kwargs": {"enable_thinking": False},
                  "response_format": {"type": "json_object"},
                  "messages": [{"role": "system", "content": prompt},
                               {"role": "user", "content": chunk}]},
            timeout=config.GRAPH_EXTRACTOR_API_TIMEOUT,
        )
        reply.raise_for_status()
        output = reply.json()["choices"][0]["message"].get("content") or ""
        try:
            facts = json.loads(output).get("relationships", [])
        except (ValueError, AttributeError):
            continue
        for fact in facts if isinstance(facts, list) else []:
            if not isinstance(fact, dict):
                continue
            source, verb, target = (str(fact.get(key) or "").strip() for key in ("source", "relation", "target"))
            words = canonical(chunk)
            names = [canonical(source), canonical(target)]
            if not all(name and f" {name} " in f" {words} " for name in names) or not verb or names[0] == names[1]:
                continue
            ids = []
            for display, normalized in zip((source, target), names):
                identifier = str(uuid5(NAMESPACE_URL, f"{workspace}/{document_id}/{normalized}"))
                entities[identifier] = {"entity_id": identifier, "name": display[:160], "normalized_name": normalized, "type": "Entity"}
                ids.append(identifier)
            key = (*ids, canonical(verb))
            relations[key] = {"source_id": ids[0], "target_id": ids[1], "relationship": verb[:100]}
    return {"document_id": document_id, "workspace": workspace, "entities": list(entities.values()),
            "relations": list(relations.values())}
