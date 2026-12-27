import json
import os
import sys
import time
import uuid

import requests
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from config import RAGConfig
from notebooklm.legacy_graph_client import Neo4jGraphClient
base = os.getenv("NEXUS_TEST_URL", "http://127.0.0.1:8505").rstrip("/") + "/api/v1"
sid=str(uuid.uuid4())
headers={"X-Session-ID":sid}
for _ in range(30):
 try:
  if requests.get(base+"/files",headers=headers,timeout=2).ok: break
 except requests.RequestException: pass
 time.sleep(1)
for filename,text in [
 ("Staff assignment.txt","Maya Chen leads the Coastal Survey Team."),
 ("Equipment assignment.md","The Coastal Survey Team operates the Seabird drone.")
]:
 r=requests.post(base+"/upload/files",headers=headers,files={"file":(filename,text.encode())},timeout=30)
 r.raise_for_status()
for _ in range(80):
 docs=requests.get(base+"/files",headers=headers,timeout=10).json()
 if len(docs)==2 and all(doc["status"]!="indexing" for doc in docs): break
 time.sleep(2)
assert all(doc["status"]=="indexed" for doc in docs),docs
print("Upload-only graph ingestion", [(doc["name"],doc["warnings"]) for doc in docs])
graph=Neo4jGraphClient(RAGConfig())
try:
 paths=graph.query_paths("Seabird drone", max_hops=6, allowed_doc_ids=[d["id"] for d in docs])
 assert any({"Maya Chen", "Seabird drone"} <= {n["name"] for n in path["nodes"]} for path in paths), paths
 print("Cross-document Neo4j path verified",len(paths))
finally: graph.close()
def chat(query, selected=None):
 payload={"query":query}
 if selected is not None: payload["sources"]=selected
 with requests.post(base+"/chat",headers=headers,json=payload,stream=True,timeout=180) as response:
  response.raise_for_status()
  for line in response.iter_lines(decode_unicode=True):
   if line.startswith("event: "): event=line[7:]
   elif line.startswith("data: ") and event in {"answer","error"}:
    answer=json.loads(line[6:])
    assert event=="answer",answer
    print(query,json.dumps({k:answer[k] for k in ("answer","verified","cited_ids","retrieval_ms","token_usage")}))
    return answer
answer=chat("Who leads the team that operates the Seabird drone?")
assert answer["verified"] and len(answer["cited_ids"])==2 and "Maya Chen" in answer["answer"],answer
assert not chat("What is the Seabird drone's purchase price?")["verified"]
other={"X-Session-ID":str(uuid.uuid4())}
assert requests.get(base+"/files",headers=other,timeout=10).json()==[]
assert requests.delete(base+"/files/"+docs[0]["id"],headers=other,timeout=10).status_code==404
ids=[d["source_id"] for d in docs]
ev=requests.post(base+"/evaluate",headers=headers,json={"query":"Who leads the team that operates the Seabird drone?","expected_answer":"Maya Chen leads the Coastal Survey Team that operates the Seabird drone.","expected_sources":ids},timeout=180)
ev.raise_for_status()
print("Evaluation modes",[(row["mode"],row["faithfulness"],row["context_recall"],row["retrieval_ms"]) for row in ev.json()])
doc=docs[0]
url=base+"/files/"+doc["id"]
r=requests.post(url+"/reindex",headers=headers,timeout=10)
assert r.status_code==202,r.text
for _ in range(80):
 updated=next(d for d in requests.get(base+"/files",headers=headers,timeout=10).json() if d["id"]==doc["id"])
 if updated["status"]!="indexing": break
 time.sleep(2)
assert updated["version"]==2 and updated["source_id"]!=doc["source_id"]
r=requests.delete(url,headers=headers,timeout=30)
assert r.status_code==204,r.text
assert len(requests.get(base+"/files",headers=headers,timeout=10).json())==1
assert requests.post(base+"/chat",headers=headers,json={"query":"Who leads the team?","sources":[updated["source_id"]]},timeout=10).status_code==422
graph=Neo4jGraphClient(RAGConfig())
try:
 nodes,_,_=graph.driver.execute_query("MATCH (n:Entity) WHERE n.doc_id IN $ids RETURN count(n) AS total",ids=updated["attempts"])
 assert nodes[0]["total"]==0
finally: graph.close()
from weaviate.classes.query import Filter
config=RAGConfig()
with config.get_weaviate_client() as client:
  for source in (doc["source_id"],updated["source_id"]):
   vectors=client.collections.get(config.WEAVIATE_TEXT_CLASS).aggregate.over_all(filters=Filter.by_property("document_uuid").equal(source))
   assert vectors.total_count==0
print("Reindex, physical deletion from both stores, and workspace isolation verified.")

for remaining in requests.get(base+"/files", headers=headers, timeout=10).json():
    requests.delete(base+"/files/"+remaining["id"], headers=headers, timeout=30).raise_for_status()
