
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.documents import Document
from openai import OpenAI
import re
import os

os.environ["OPENAI_API_KEY"] = ""
os.environ["OPENAI_BASE_URL"] = ""
OPENAI_API_KEY = ""
PERSIST_DIR = r"D:\WORK\neo4j\chroma_db_v3_pageid"  # 你的库目录
TXT_SOURCE = "JP_2025-2026Scholarship_Pamphlet.txt"  # 你的txt文件名
client = OpenAI(
    api_key=os.environ["OPENAI_API_KEY"],
    base_url=os.environ["OPENAI_BASE_URL"]
)

llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0.2,
    api_key=os.environ["OPENAI_API_KEY"],
    base_url=os.environ["OPENAI_BASE_URL"]
)
import time

def safe_invoke(llm, messages):
    for i in range(5):
        try:
            return llm.invoke(messages)
        except Exception as e:
            if "429" in str(e) or "RateLimit" in str(e):
                wait = 2 * (i + 1)
                print(f"[Retry {i+1}] Waiting {wait}s...")
                time.sleep(wait)
            else:
                raise e
    raise Exception("LLM failed after retries")
emb = OpenAIEmbeddings(
    model="text-embedding-3-small",
    api_key=os.environ["OPENAI_API_KEY"],
    base_url=os.environ["OPENAI_BASE_URL"]
)



db = Chroma(persist_directory=PERSIST_DIR, embedding_function=emb,collection_name="langchain")


# --- 工具：去重合并（让 TXT 优先）---
def merge_preferring_txt(docs_txt, docs_all, k=8):
    seen = set()
    merged = []

    def add_list(lst):
        for d in lst:
            key = (d.metadata.get("source"), d.page_content[:80])
            if key in seen:
                continue
            seen.add(key)
            merged.append(d)
            if len(merged) >= k:
                return

    add_list(docs_txt)  # 先塞 TXT
    if len(merged) < k:
        add_list(docs_all)  # 再补全全库
    return merged


# --- 主检索：混合模式（TXT 优先）---
def retrieve_mixed(question: str, k_all=8, k_txt=4):
    # 1) 全库召回
    docs_all = db.similarity_search(question, k=k_all)
    # 2) 只从 TXT 召回（注意用 $eq，不要 $contains）
    docs_txt = db.similarity_search(
        question, k=k_txt,
        filter={"source": {"$eq": TXT_SOURCE}}
    )
    # 3) 合并去重，TXT 优先
    return merge_preferring_txt(docs_txt, docs_all, k=k_all)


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


# 用你原来取到的 snippets 生成回答；只新增"按提问语言输出"
def generate_answer(question: str, snippets: list) -> str:
    target_lang = detect_lang(question)
    feed = "\n\n".join(s.page_content[:1000] for s in snippets) if snippets else ""
    system_msg = (
        f"You are a helpful university assistant. "
        f"Answer ONLY in {target_lang}. "
        f"Do not switch languages or add translations. Be concise and factual."
    )
    user_msg = f"Question: {question}\n\nContext (may be empty, use only if relevant):\n{feed}"
    llm = ChatOpenAI(
        api_key=OPENAI_API_KEY,
        model="gpt-4o-mini",
        temperature=0.2,
    )
    resp = safe_invoke(llm,[{"role": "system", "content": system_msg},
                       {"role": "user", "content": user_msg}])
    return resp.content


def generate_answer_cn(question: str, snippets: list) -> str:
    feed = "\n".join(s.page_content.strip()[:1000] for s in snippets)
    prompt = f"""你是留学生支援助手。请根据给定资料作答，若资料没有明确信息就说不知道。请先自动判断"用户问题"的语言，然后**务必用该语言**回答，并保持简明准确。
    问题：{question}
    资料：
    {feed}
    回答："""
    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": "你是一个多语言助理。回答语言必须与用户问题相同。"},
            {"role": "user", "content": prompt}
        ],
        temperature=0.2,
    )
    return resp.choices[0].message.content.strip()


# --- 向量检索接口（供外部调用）---
def vector_retrieve(question: str, k=8, mode="mixed") -> list:
    """
    向量检索接口
    返回: Document 列表
    """
    if mode == "txt":
        return db.similarity_search(
            question, k=k,
            filter={"source": {"$eq": TXT_SOURCE}}
        )
    elif mode == "all":
        return db.similarity_search(question, k=k)
    else:
        return retrieve_mixed(question, k_all=k, k_txt=k//2)


# --- 对外接口：
def answer(question: str, mode: str = "mixed") -> str:
    """
    mode:
      - "mixed": 混合检索，TXT 优先（推荐）
      - "txt":   只用 TXT
      - "all":   只用全库
    """
    if mode == "txt":
        snippets = db.similarity_search(
            question, k=8,
            filter={"source": {"$eq": TXT_SOURCE}}
        )
    elif mode == "all":
        snippets = db.similarity_search(question, k=8)
    else:
        snippets = retrieve_mixed(question, k_all=8, k_txt=4)
    return generate_answer(question, snippets)


# ============ 测试 ============
if __name__ == "__main__":
    qs = [

        "我想更新在留卡要怎么做"
    ]
    for q in qs:
        print("Q:", q)
        print(answer(q, mode="mixed"))
        print("\n" + "-" * 80 + "\n")