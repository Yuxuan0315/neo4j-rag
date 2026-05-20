
import os
from neo4j import GraphDatabase
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

# KG_RAG_2.py
import os
from typing import Any, Dict, List, Optional

from neo4j import GraphDatabase
from langchain_openai import ChatOpenAI

# ========== OpenAI 配置 ==========
# 你自己在外部设置 OPENAI_API_KEY / OPENAI_BASE_URL 也可以
OPENAI_API_KEY = ""
OPENAI_BASE_URL = os.environ.get("OPENAI_BASE_URL", None)

os.environ["OPENAI_API_KEY"] =""

if OPENAI_BASE_URL:
    llm = ChatOpenAI(temperature=0, base_url=OPENAI_BASE_URL, api_key=OPENAI_API_KEY)
else:
    llm = ChatOpenAI(temperature=0, api_key=OPENAI_API_KEY)

# ========== Neo4j 配置 ==========
NEO4J_URI = "bolt://localhost:7687"
NEO4J_USER = "neo4j"
NEO4J_PASSWORD = ""
NEO4J_DB = "neo4j"

# ========== Fulltext index name ==========
FULLTEXT_INDEX = "page_fulltext"


def run_cypher(cypher_query: str, params: Optional[Dict[str, Any]] = None) -> list:
    """执行 Cypher 查询并返回结果（支持参数）"""
    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
    results = []
    params = params or {}

    with driver.session() as session:
        cypher_results = session.run(cypher_query, params)
        for record in cypher_results:
            results.append(dict(record))

    driver.close()
    return results


def generate_cypher() -> str:
    """
    真实搜索：用 fulltext index 按用户问题检索 Page
    只负责返回 Cypher 模板；具体 query 通过参数 $q 传入
    """
    return f"""
    CALL db.index.fulltext.queryNodes($index_name, $q) YIELD node, score
    WITH node AS p, score
    WHERE p:Page AND p.page_id IS NOT NULL
    RETURN
        p.page_id AS page_id,
        p.title   AS title,
        p.url     AS url,
        p.category AS category,
        score     AS score
    ORDER BY score DESC
    LIMIT $limit
    """


def kg_query(question: str, limit: int = 20) -> dict:
    """
    KG 查询接口（真实搜索）
    返回:
      {
        "cypher": "...",
        "params": {...},
        "results": [ {page_id,title,url,score,...}, ... ],
        "context": "可读文本"
      }
    """
    cypher_query = generate_cypher()
    params = {
        "index_name": FULLTEXT_INDEX,
        "q": question,
        "limit": int(limit)
    }

    raw_data = run_cypher(cypher_query, params=params)

    # 可读上下文（给你 debug 或者给 hybrid 用）
    lines = []
    for r in raw_data:
        pid = r.get("page_id")
        title = r.get("title")
        url = r.get("url")
        score = r.get("score")
        lines.append(f"- page_id={pid} | score={score:.3f} | title={title} | url={url}")
    context_text = "\n".join(lines)

    return {
        "cypher": cypher_query,
        "params": params,
        "results": raw_data,
        "context": context_text
    }


# ========== 可选：KG-only 直接回答（不建议作为最终答案来源） ==========
# 因为 KG 返回的是 page_id/url，不含正文。真正正文你应该从 Chroma 拿。
def kg_answer(question: str) -> str:
    kg = kg_query(question, limit=10)
    if not kg["results"]:
        return "未找到相关页面（KG fulltext 无命中）。"

    prompt = f"""你是留学生支援助手。
下面是知识图谱检索命中的页面列表（仅包含 page_id/title/url/score）。
请你告诉用户：应该优先查看哪些页面，并说明原因。

用户问题：{question}

命中页面：
{kg["context"]}
"""
    resp = llm.invoke(prompt)
    return resp.content if hasattr(resp, "content") else str(resp)


if __name__ == "__main__":
    q = "奖学金申请条件是什么？"
    print("问题:", q)
    out = kg_query(q, limit=10)
    print(out["context"])