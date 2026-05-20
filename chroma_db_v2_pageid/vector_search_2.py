# -*- coding: utf-8 -*-
import os
import re
from typing import List, Optional, Dict, Any

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_chroma import Chroma

# =========================
# 基础配置（按你实际改）
# =========================
OPENAI_API_KEY = ""  # 也可以直接写死：OPENAI_API_KEY = ""
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "")

PERSIST_DIR = r"D:\WORK\neo4j\chroma_db_v3_pageid"  # 你的库目录（v3）
COLLECTION_NAME = "langchain_v3"  # ✅ 重点：要和你 check_chroma 看到的一致！

# 如果你还想保留“TXT 优先”的逻辑，就填你 TXT 的 source 值（必须与写入 metadata['source'] 一致）
TXT_SOURCE = "JP_2025-2026Scholarship_Pamphlet.txt"

# 写入环境变量（给 OpenAI SDK / LangChain 用）
os.environ["OPENAI_API_KEY"] =""
os.environ["OPENAI_BASE_URL"] =""

# =========================
# LLM & Embeddings
# =========================
llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0.2,
    api_key=OPENAI_API_KEY,
    base_url=OPENAI_BASE_URL
)

emb = OpenAIEmbeddings(
    model="text-embedding-3-small",
    api_key=OPENAI_API_KEY,
    base_url=OPENAI_BASE_URL
)

# ✅ 重点：连接到正确的 collection
db = Chroma(
    persist_directory=PERSIST_DIR,
    embedding_function=emb,
    collection_name="langchain_v3"
)

# =========================
# 工具：语言检测
# =========================
def detect_lang(text: str) -> str:
    if re.search(r"[\u3040-\u30ff]", text):
        return "Japanese"
    if re.search(r"[\uac00-\ud7a3]", text):
        return "Korean"
    if re.search(r"[\u0e00-\u0e7f]", text):
        return "Thai"
    if re.search(r"[\u4e00-\u9fff]", text):
        return "Chinese"
    if re.search(r"[àâäæçéèêëîïôœùûüÿ]", text, re.I):
        return "French"
    return "English"


# =========================
# ✅ 核心：构造 where filter（支持 page_id）
# =========================
def _build_filter(
    base_filter: Optional[Dict[str, Any]] = None,
    page_ids: Optional[List[str]] = None
) -> Optional[Dict[str, Any]]:
    """
    Chroma where filter:
      - 单个条件： {"source": {"$eq": "..."}}
      - 多条件 AND： {"$and": [cond1, cond2]}

    page_ids:
      - None / [] -> 不加 page_id 过滤
      - 1 个 -> {"page_id": {"$eq": "P0302"}}
      - 多个 -> {"page_id": {"$in": ["P0302","P0081"]}}
    """
    conds = []

    if base_filter:
        conds.append(base_filter)

    if page_ids:
        page_ids = [str(x) for x in page_ids if str(x).strip()]
        if len(page_ids) == 1:
            conds.append({"page_id": {"$eq": page_ids[0]}})
        elif len(page_ids) > 1:
            conds.append({"page_id": {"$in": page_ids}})

    if not conds:
        return None
    if len(conds) == 1:
        return conds[0]
    return {"$and": conds}


# =========================
# 工具：去重合并（TXT 优先）
# =========================
def merge_preferring_txt(docs_txt, docs_all, k=8):
    seen = set()
    merged = []

    def add_list(lst):
        for d in lst:
            key = (d.metadata.get("source"), d.metadata.get("page_id"), d.page_content[:120])
            if key in seen:
                continue
            seen.add(key)
            merged.append(d)
            if len(merged) >= k:
                return

    add_list(docs_txt)  # TXT 优先
    if len(merged) < k:
        add_list(docs_all)
    return merged


# =========================
# ✅ 主检索：混合模式（支持 page_ids）
# =========================
def retrieve_mixed(
    question: str,
    k_all: int = 8,
    k_txt: int = 4,
    page_ids: Optional[List[str]] = None
):
    """
    mixed:
      1) 全库召回（可带 page_id 过滤）
      2) TXT 召回（可带 page_id 过滤）
      3) 合并去重
    """
    where_all = _build_filter(None, page_ids)
    docs_all = db.similarity_search(question, k=k_all, filter=where_all) if where_all else db.similarity_search(question, k=k_all)

    where_txt = _build_filter({"source": {"$eq": TXT_SOURCE}}, page_ids)
    docs_txt = db.similarity_search(question, k=k_txt, filter=where_txt)

    return merge_preferring_txt(docs_txt, docs_all, k=k_all)


# =========================
# 生成回答（与你原来一致，但修正：不要再创建一个没 base_url 的 llm）
# =========================
def generate_answer(question: str, snippets: list) -> str:
    target_lang = detect_lang(question)
    feed = "\n\n".join(s.page_content[:1000] for s in snippets) if snippets else ""

    system_msg = (
        f"You are a helpful university assistant. "
        f"Answer ONLY in {target_lang}. "
        f"Do not switch languages or add translations. Be concise and factual."
    )
    user_msg = f"Question: {question}\n\nContext (may be empty, use only if relevant):\n{feed}"

    resp = llm.invoke([
        {"role": "system", "content": system_msg},
        {"role": "user", "content": user_msg}
    ])
    return resp.content


# =========================
# ✅ 向量检索接口（给 hybrid_rag 调用）
# 新增参数：page_ids
# =========================
def vector_retrieve(
    question: str,
    k: int = 8,
    mode: str = "mixed",
    page_ids: Optional[List[str]] = None
) -> list:
    """
    mode:
      - "txt":   只在 TXT_SOURCE 中检索（可带 page_id 过滤）
      - "all":   全库检索（可带 page_id 过滤）
      - "mixed": TXT 优先 + 全库补全（可带 page_id 过滤）
    """
    if mode == "txt":
        where = _build_filter({"source": {"$eq": TXT_SOURCE}}, page_ids)
        return db.similarity_search(question, k=k, filter=where)

    elif mode == "all":
        where = _build_filter(None, page_ids)
        return db.similarity_search(question, k=k, filter=where) if where else db.similarity_search(question, k=k)

    else:
        return retrieve_mixed(question, k_all=k, k_txt=max(1, k // 2), page_ids=page_ids)


# =========================
# 对外接口（保留）
# =========================
def answer(question: str, mode: str = "mixed", page_ids: Optional[List[str]] = None) -> str:
    snippets = vector_retrieve(question, k=8, mode=mode, page_ids=page_ids)
    return generate_answer(question, snippets)


# =========================
# 测试
# =========================
if __name__ == "__main__":
    qs = [
        "奖学金怎么申请？",
        "How to apply for scholarships?"
    ]
    for q in qs:
        print("Q:", q)
        # 测试：不加 page_id
        print(answer(q, mode="mixed"))
        print("\n" + "-" * 80 + "\n")

    # 测试：加 page_id（示例）
    test_page_ids = ["P0302", "P0081"]
    for q in qs:
        print("Q:", q)
        print("Filter page_ids =", test_page_ids)
        print(answer(q, mode="all", page_ids=test_page_ids))
        print("\n" + "-" * 80 + "\n")
