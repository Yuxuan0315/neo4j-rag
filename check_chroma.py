import os
import chromadb

CHROMA_PERSIST_DIR = r"D:\WORK\neo4j\chroma_db_v3_pageid"  # 先用你现在这一条

print("persist_dir =", CHROMA_PERSIST_DIR)
print("exists =", os.path.exists(CHROMA_PERSIST_DIR))
print("files =", os.listdir(CHROMA_PERSIST_DIR)[:20])

client = chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)

cols = client.list_collections()
print("collections =", [c.name for c in cols])

for c in cols:
    col = client.get_collection(c.name)
    print(c.name, "count =", col.count())

# ====== 取出 langchain collection 的几条样本，检查 metadata 里有没有 page_id ======
target_name = "langchain_v3"
col = client.get_collection(target_name)

# 随便拿前 5 条（include metadatas）
sample = col.get(
    limit=5,
    include=["metadatas", "documents"]
)

print("\n==== SAMPLE CHECK ====")
for i in range(len(sample["ids"])):
    meta = (sample["metadatas"][i] or {})
    doc_preview = (sample["documents"][i] or "")[:60].replace("\n", " ")
    print(f"[{i}] id={sample['ids'][i]}")
    print("    keys:", list(meta.keys()))
    print("    page_id:", meta.get("page_id"))
    print("    url:", meta.get("url"))
    print("    doc:", doc_preview)