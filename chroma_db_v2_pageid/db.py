# -*- coding: utf-8 -*-
import os
import csv
import re
import requests
import pandas as pd
from io import BytesIO
from pathlib import Path
from bs4 import BeautifulSoup

from langchain.schema import Document
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter

# ---------------------------
# ✅ 必填：你的 OpenAI key
# ---------------------------
OPENAI_API_KEY = ""

# ---------------------------
# ✅ 你的 page_map.csv（url,page_id）
# 只保留一个来源，别重复 load
# ---------------------------
PAGE_MAP_CSV = r"D:\WORK\neo4j\page_map.csv"

# ---------------------------
# ✅ 你要写入的 URL 列表 CSV（里面有 url 列）
# 你原来是 CSV_PATH="page_map.csv"，也可以
# 但建议区分清楚：page_map.csv(映射) vs urls.csv(要爬的)
# 如果你就是用同一个 page_map.csv 来爬，也没问题
# ---------------------------
CSV_PATH = r"D:\WORK\neo4j\page_map.csv"

# ---------------------------
# ✅ Chroma 持久化目录：必须是“目录”，不要写成 ...\dir\dir 这种套娃
# 你之前截图出现过 chroma_db_v2_pageid\chroma_db_v2_pageid，就是这里路径写错/重复了
# ---------------------------
PERSIST_DIR = r"D:\WORK\neo4j\chroma_db_v3_pageid"

# ✅ 关键：指定 collection_name，避免你查的是 default 但其实都写到 langchain 里了
COLLECTION_NAME = "langchain_v3"

BATCH_SIZE = 50
EMB_MODEL = "text-embedding-3-small"
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}

# ------- 可选：更稳的解码 -------
try:
    from charset_normalizer import from_bytes
    def smart_decode_bytes(b: bytes) -> str:
        best = from_bytes(b).best()
        return str(best) if best else b.decode("utf-8", errors="ignore")
except Exception:
    def smart_decode_bytes(b: bytes) -> str:
        return b.decode("utf-8", errors="ignore")

# ------- 可选：PDF 文本抽取（没装就跳过 PDF） -------
try:
    import fitz  # PyMuPDF
    HAS_PYMUPDF = True
except Exception:
    HAS_PYMUPDF = False


# =========================================================
# ✅ 必须：URL 规范化（你 page_id 全 None 的核心原因大概率是 url 不一致）
# =========================================================
def norm(u: str) -> str:
    u = (u or "").strip()
    u = u.split("#", 1)[0]
    u = u.split("?", 1)[0]
    if u.endswith("/"):
        u = u[:-1]
    return u


# =========================================================
# ✅ 必须：加载 URL_TO_PAGEID（用 norm(url) 做 key）
# 你原先 load 了两遍，还用不同 encoding；这里统一且保证不漏
# =========================================================
URL_TO_PAGEID = {}
try:
    with open(PAGE_MAP_CSV, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            u = norm(row.get("url") or "")
            pid = (row.get("page_id") or "").strip()
            if u and pid:
                URL_TO_PAGEID[u] = pid
except Exception as e:
    print("[page_map.csv] load failed:", e)

print("URL_TO_PAGEID loaded:", len(URL_TO_PAGEID))


def detect_url_from_row(row: pd.Series) -> str:
    v = row.get("url")
    if isinstance(v, str) and v.strip().startswith("http"):
        return v.strip()
    return ""


def is_pdf_url(u: str) -> bool:
    return u.lower().endswith(".pdf")


# =========================================================
# ✅ 必须：抓取时返回 final_url
# 你 allow_redirects=True 时，真正抓到的页面可能变成 r.url
# 如果 page_map.csv 记录的是最终 url，而你用原 url 去查，就会 None
# =========================================================
def fetch_html_text(url: str) -> tuple[str, str]:
    r = requests.get(url, headers=HEADERS, timeout=25, allow_redirects=True)
    r.raise_for_status()
    final_url = r.url  # 关键
    html = smart_decode_bytes(r.content)

    soup = BeautifulSoup(html, "lxml")
    for tag in soup(["script", "style", "noscript", "header", "footer", "nav", "aside"]):
        tag.decompose()
    txt = soup.get_text("\n")

    txt = re.sub(r"[ \t\r\f]+", " ", txt)
    txt = re.sub(r"\n{2,}", "\n", txt).strip()

    lines = []
    for ln in txt.split("\n"):
        ln = ln.strip()
        if not ln:
            continue
        if re.fullmatch(r"[0-9\-\s/.:]+", ln):
            continue
        lines.append(ln)

    return "\n".join(lines), final_url


def fetch_pdf_text(url: str) -> tuple[str, str]:
    if not HAS_PYMUPDF:
        return "", url
    r = requests.get(url, headers=HEADERS, timeout=40, allow_redirects=True)
    r.raise_for_status()
    final_url = r.url  # 关键
    b = BytesIO(r.content)
    doc = fitz.open(stream=b, filetype="pdf")
    parts = []
    for p in doc:
        t = p.get_text("text")
        if t:
            parts.append(t)
    return "\n".join(parts).strip(), final_url


def make_splitter() -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter(
        chunk_size=700,
        chunk_overlap=120,
        separators=["\n\n", "\n", "。", "、", "；", "，", ".", " ", ""],
        length_function=len,
    )


# =========================================================
# ✅ 必须：写入 metadata 时 page_id 必须可命中
# 逻辑：优先用 final_url 查；查不到再用原 url 查
# 都用 norm() 后再查
# =========================================================
def docs_from_url(url: str, topic: str = "") -> list[Document]:
    try:
        if is_pdf_url(url):
            text, final_url = fetch_pdf_text(url)
        else:
            text, final_url = fetch_html_text(url)
    except Exception as e:
        print(f"[抓取失败] {url} -> {e}")
        return []

    if not text or len(text) < 80:
        return []

    url_n = norm(url)
    final_n = norm(final_url)

    page_id = URL_TO_PAGEID.get(final_n) or URL_TO_PAGEID.get(url_n)

    splitter = make_splitter()
    chunks = splitter.split_text(text)

    docs = []
    for i, ch in enumerate(chunks):
        ch = ch.strip()
        if 50 <= len(ch) <= 2000:
            docs.append(Document(
                page_content=ch,
                metadata={
                    # 保留 source，但统一存规范化后的 url，避免后续对齐炸
                    "source": final_n,
                    "url": final_n,
                    "page_id": page_id,   # ✅ 确保写入
                    "topic": topic,
                    "idx": i
                }
            ))
    return docs


def main():
    df = pd.read_csv(CSV_PATH, encoding="utf-8-sig")
    print("CSV 行数:", len(df))

    emb = OpenAIEmbeddings(api_key=OPENAI_API_KEY, model=EMB_MODEL, chunk_size=8)

    # ✅ 必须：指定 collection_name，避免你查 default=0 但实际写入了 langchain
    db = Chroma(
        persist_directory=PERSIST_DIR,
        embedding_function=emb,
        collection_name=COLLECTION_NAME
    )

    total_chunks = 0
    batch_docs: list[Document] = []

    for i, row in df.iterrows():
        url = detect_url_from_row(row)
        if not url.startswith("http"):
            continue

        docs = docs_from_url(url)
        if not docs:
            continue

        batch_docs.extend(docs)
        total_chunks += len(docs)

        if len(batch_docs) >= BATCH_SIZE:
            db.add_documents(batch_docs)
            print(f"✅ 已写入分片累计: {total_chunks} （进度：{i+1}/{len(df)}）")
            batch_docs = []

    if batch_docs:
        db.add_documents(batch_docs)
        print(f"✅ 已写入分片累计: {total_chunks} （最终）")

    # ✅ 确认 count（这个是你真正写入的 collection 的 count）
    try:
        print("📦 Chroma 最终条数：", db._collection.count())
    except Exception:
        pass

    print("📌 collection_name：", COLLECTION_NAME)
    print("📁 存储目录：", Path(PERSIST_DIR).resolve())


if __name__ == "__main__":
    main()
