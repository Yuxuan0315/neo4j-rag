# -*- coding: utf-8 -*-
"""
hybird_rag_2.py  (FINAL INTEGRATED)
- Real KG search (Neo4j) -> real page_id
- Vector search (Chroma) scoped by page_id
- Chatbot-style answer (no "Sources:" block, no page_id/debug in final answer)
- Console shows KG decision report when verbose=True
"""

import os
import re
import json
from typing import Dict, List, Tuple, Optional, Set

from neo4j import GraphDatabase

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_chroma import Chroma


# ==============================
# ✅ Config (edit if needed)
# ==============================
NEO4J_URI = os.environ.get("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.environ.get("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.environ.get("NEO4J_PASSWORD", "")
NEO4J_DB = os.environ.get("NEO4J_DB", "neo4j")

# Your Chroma DB
CHROMA_PERSIST_DIR = os.environ.get("CHROMA_PERSIST_DIR", r"D:\WORK\neo4j\chroma_db_v3_pageid")
# Try primary name first, then fallback to "langchain"
CHROMA_COLLECTION_PRIMARY = os.environ.get("CHROMA_COLLECTION_NAME", "langchain_v3")
CHROMA_COLLECTION_FALLBACK = os.environ.get("CHROMA_COLLECTION_FALLBACK", "langchain")
CHROMA_EMB_MODEL = os.environ.get("CHROMA_EMB_MODEL", "text-embedding-3-small")

# OpenAI
OPENAI_API_KEY = ""
OPENAI_BASE_URL = os.environ.get("OPENAI_BASE_URL")  # optional proxy base_url


# ==============================
# ✅ Utilities
# ==============================
def detect_lang(text: str) -> str:
    """Return language name for generation constraint."""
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


def _get_llm(temperature: float = 0.2) -> ChatOpenAI:
    if OPENAI_BASE_URL:
        return ChatOpenAI(
            model="gpt-4o-mini",
            temperature=temperature,
            api_key=OPENAI_API_KEY,
            base_url=OPENAI_BASE_URL,
        )
    return ChatOpenAI(
        model="gpt-4o-mini",
        temperature=temperature,
        api_key=OPENAI_API_KEY,
    )


def _get_embeddings() -> OpenAIEmbeddings:
    if OPENAI_BASE_URL:
        return OpenAIEmbeddings(
            model=CHROMA_EMB_MODEL,
            api_key=OPENAI_API_KEY,
            base_url=OPENAI_BASE_URL,
        )
    return OpenAIEmbeddings(
        model=CHROMA_EMB_MODEL,
        api_key=OPENAI_API_KEY,
    )


def _normalize_pid(pid) -> Optional[str]:
    if pid is None:
        return None
    s = str(pid).strip()
    if not s:
        return None
    # remove accidental quotes
    s = s.strip('"').strip("'").strip()
    return s or None


def extract_keywords(question: str, max_kw: int = 12) -> List[str]:
    """
    Better keyword extractor:
    - CJK: split into meaningful parts (2~4 chars) + dictionary synonyms
    - EN : keep words >= 3 chars
    """
    q = (question or "").strip()
    if not q:
        return []

    q_lower = q.lower()

    # ---- 1) basic CJK chunks (>=2 chars) ----
    cjk_chunks = re.findall(r"[\u4e00-\u9fff]{2,}", q)

    # ---- 2) break long CJK chunk into smaller n-grams (2~4) ----
    grams: List[str] = []
    for chunk in cjk_chunks:
        chunk = chunk.strip()
        if len(chunk) <= 4:
            grams.append(chunk)
        else:
            # generate 2-gram and 3-gram windows
            for n in (2, 3, 4):
                for i in range(0, len(chunk) - n + 1):
                    grams.append(chunk[i:i+n])

    # ---- 3) English words ----
    en_words = re.findall(r"[A-Za-z]{3,}", q_lower)

    # ---- 4) synonym expansion (very important for JP sites) ----
    # You can extend this mapping anytime.
    synonyms = []
    if ("奖学金" in q) or ("奨学" in q) or ("scholarship" in q_lower):
        synonyms += ["奖学金", "奨学金", "scholarship", "学費", "授業料", "tuition", "fee"]
    if ("申请" in q) or ("申請" in q) or ("apply" in q_lower):
        synonyms += ["申请", "申請", "apply", "application", "募集", "応募"]
    if ("活动" in q) or ("イベント" in q) or ("event" in q_lower):
        synonyms += ["活动", "イベント", "event", "events", "news", "お知らせ"]
    if ("课表" in q) or ("時間割" in q) or ("timetable" in q_lower):
        synonyms += ["课表", "時間割", "timetable", "syllabus", "履修"]

    raw = grams + en_words + synonyms + cjk_chunks

    # ---- 5) stopwords ----
    stop = {
        "什么", "怎么", "哪里", "如何", "信息", "办法", "方法",
        "请问", "一下", "关于", "有没有", "可以", "在哪", "在哪儿",
        "大学", "同志社", "学校", "网站",
        "what", "where", "when", "how", "find", "information",
        "about", "the", "and", "for", "with", "from", "please", "help", "tell", "me",
    }

    out: List[str] = []
    seen = set()
    for w in raw:
        w2 = (w or "").strip()
        if not w2:
            continue
        if w2.lower() in stop:
            continue

        # de-duplicate case-insensitive
        key = w2.lower()
        if key in seen:
            continue
        seen.add(key)

        out.append(w2)
        if len(out) >= max_kw:
            break

    return out


# ==============================
# ✅ Neo4j (KG search) - real search
# ==============================
def run_cypher(cypher: str, params: Optional[Dict] = None) -> List[Dict]:
    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
    rows: List[Dict] = []
    try:
        with driver.session(database=NEO4J_DB) as session:
            res = session.run(cypher, params or {})
            for r in res:
                rows.append(dict(r))
    finally:
        driver.close()
    return rows


def kg_search_pages(question: str, limit: int = 30) -> Dict:
    """
    Real KG search:
    1) Extract keywords from question
    2) Query Page nodes by title/url/category CONTAINS keywords
    3) Score + sort in python
    Returns:
      {
        "keywords": [...],
        "cypher": "...",
        "pages": [{"page_id","title","url","category","score"}, ...]
      }
    """
    kws = extract_keywords(question, max_kw=8)

    # If no keywords, do a very small fallback: return recent/any pages
    if not kws:
        cypher = """
        MATCH (p:Page)
        RETURN p.page_id AS page_id, p.title AS title, p.url AS url, p.category AS category
        LIMIT $limit
        """
        raw = run_cypher(cypher, {"limit": int(limit)})
        pages = []
        for r in raw:
            pid = _normalize_pid(r.get("page_id"))
            if not pid:
                continue
            pages.append({
                "page_id": pid,
                "title": r.get("title"),
                "url": r.get("url"),
                "category": r.get("category"),
                "score": 0.0
            })
        return {"keywords": [], "cypher": cypher.strip(), "pages": pages}

    cypher = """
    MATCH (p:Page)
    WHERE any(k IN $kws WHERE
        coalesce(toLower(p.title), '') CONTAINS k OR
        coalesce(toLower(p.url), '') CONTAINS k OR
        coalesce(toLower(p.category), '') CONTAINS k
    )
    RETURN p.page_id AS page_id, p.title AS title, p.url AS url, p.category AS category
    LIMIT $limit
    """
    raw = run_cypher(cypher, {"kws": kws, "limit": int(limit)})

    # scoring: count keyword hits in title/url/category
    pages = []
    for r in raw:
        pid = _normalize_pid(r.get("page_id"))
        if not pid:
            continue
        title = (r.get("title") or "")
        url = (r.get("url") or "")
        cat = (r.get("category") or "")
        blob = f"{title} {url} {cat}".lower()

        score = 0.0
        for k in kws:
            if k and k in blob:
                score += 1.0
        pages.append({
            "page_id": pid,
            "title": title,
            "url": url,
            "category": cat,
            "score": float(score),
        })

    pages.sort(key=lambda x: x["score"], reverse=True)
    return {"keywords": kws, "cypher": cypher.strip(), "pages": pages}


def extract_page_ids(pages: List[Dict]) -> List[str]:
    seen: Set[str] = set()
    out: List[str] = []
    for p in pages or []:
        pid = _normalize_pid(p.get("page_id"))
        if pid and pid not in seen:
            seen.add(pid)
            out.append(pid)
    return out


# ==============================
# ✅ Chroma vector retrieval (page_id scoped)
# ==============================
def _open_chroma(collection_name: str) -> Chroma:
    emb = _get_embeddings()
    return Chroma(
        persist_directory=CHROMA_PERSIST_DIR,
        collection_name=collection_name,
        embedding_function=emb,
    )


def vector_retrieve_scoped(question: str, page_ids: List[str], k: int = 8):
    """
    Try native Chroma filter: {"page_id": {"$in": page_ids}}
    Fallback: retrieve larger set then python filter.
    """
    if not page_ids:
        return []

    # Try primary collection then fallback
    last_err = None
    for col in [CHROMA_COLLECTION_PRIMARY, CHROMA_COLLECTION_FALLBACK]:
        try:
            db = _open_chroma(col)
            try:
                where = {"page_id": {"$in": page_ids}}
                docs = db.similarity_search(question, k=int(k), filter=where)
                if docs:
                    return docs
            except Exception as e:
                last_err = e

            # fallback python filtering
            docs_all = db.similarity_search(question, k=max(int(k) * 4, 30))
            pid_set = set(page_ids)
            filtered = [d for d in docs_all if _normalize_pid(d.metadata.get("page_id")) in pid_set]
            if filtered:
                return filtered[: int(k)]
        except Exception as e:
            last_err = e
            continue

    # failed
    return []


def vector_retrieve_global(question: str, k: int = 8):
    """
    Global vector retrieval without page_id constraint (fallback).
    """
    for col in [CHROMA_COLLECTION_PRIMARY, CHROMA_COLLECTION_FALLBACK]:
        try:
            db = _open_chroma(col)
            return db.similarity_search(question, k=int(k)) or []
        except Exception:
            continue
    return []


# ==============================
# ✅ Decision Maker (KG -> strategy)
# ==============================
class KGDecisionMaker:
    INTENT_RULES = {
        "scholarship": {
            "keywords": ["奨学", "学費", "免除", "scholarship", "tuition", "fee", "grant"],
            "need_vector": True,
            "reason": "奖学金/学费类问题：KG先定位相关页面，再用向量检索正文细节"
        },
        "department": {
            "keywords": ["学部", "専攻", "研究科", "department", "faculty", "major", "学科"],
            "need_vector": True,
            "reason": "学院/专业类：KG定位页面结构，向量补充具体说明"
        },
        "graduate": {
            "keywords": ["大学院", "修士", "博士", "graduate", "master", "phd"],
            "need_vector": True,
            "reason": "研究生项目：KG定位招生页面，向量补充细节"
        },
        "research": {
            "keywords": ["研究", "研究室", "教授", "research", "lab", "professor"],
            "need_vector": True,
            "reason": "研究/实验室：KG定位页面，向量补充项目与说明"
        },
        "transportation": {
            "keywords": ["怎么走", "怎么去", "路线", "交通", "how to get", "direction", "access"],
            "need_vector": True,
            "reason": "交通/访问：KG定位access页面，向量补充更具体路线文字"
        },
        "medical": {
            "keywords": ["病院", "クリニック", "clinic", "hospital", "医疗", "看病"],
            "need_vector": True,
            "reason": "医疗：KG定位相关页面，向量补充服务与流程"
        },
        "housing": {
            "keywords": ["寮", "宿舎", "dormitory", "housing", "賃貸", "rent"],
            "need_vector": True,
            "reason": "住宿：KG定位页面，向量补充申请流程与条件"
        }
    }

    def classify_intent(self, question: str) -> Tuple[str, List[str], float]:
        q = question.lower()
        best_intent = "general"
        best_matches: List[str] = []
        best_score = 0.0
        for intent, rule in self.INTENT_RULES.items():
            matches = [kw for kw in rule["keywords"] if kw.lower() in q]
            if matches:
                score = len(matches) / max(len(rule["keywords"]), 1)
                if score > best_score:
                    best_score = score
                    best_intent = intent
                    best_matches = matches
        return best_intent, best_matches, best_score

    def decide_k(self, intent: str, kg_pages_count: int, confidence: float) -> int:
        # More KG pages -> smaller k scoped
        if kg_pages_count >= 20:
            return 6
        if kg_pages_count >= 10:
            return 8
        if kg_pages_count >= 3:
            return 10
        return 12

    def decide(self, question: str) -> Dict:
        intent, matched, conf = self.classify_intent(question)

        # real KG search
        kg = kg_search_pages(question, limit=50)
        kg_pages = kg["pages"]
        kg_page_ids = extract_page_ids(kg_pages)

        # strategy
        if kg_page_ids:
            k = self.decide_k(intent, len(kg_pages), conf)
            strategy = "vector_page_scoped"
            reason = self.INTENT_RULES.get(intent, {}).get("reason") or "KG先定位页面，再向量检索正文"
        else:
            k = 8
            strategy = "fallback_vector_all"
            reason = "KG未命中有效页面，回退到全库向量检索"

        return {
            "intent": intent,
            "matched_keywords": matched,
            "confidence": float(conf),
            "kg_keywords": kg["keywords"],
            "cypher": kg["cypher"],
            "kg_pages": kg_pages,
            "kg_page_ids": kg_page_ids,
            "strategy": strategy,
            "k": int(k),
            "decision_reason": reason,
        }


def print_kg_decision_report(decision: Dict):
    intent = decision.get("intent")
    matched_keywords = decision.get("matched_keywords") or []
    confidence = decision.get("confidence", 0.0)
    strategy = decision.get("strategy")
    k = decision.get("k")
    reason = decision.get("decision_reason")
    kg_pages = decision.get("kg_pages") or []
    cypher = decision.get("cypher", "")

    print("\n" + "=" * 78)
    print("【KG 决策验证报告（真实搜索）】")
    print("-" * 78)
    print(f"问题意图: {intent}")
    print(f"匹配关键词: {', '.join(matched_keywords) if matched_keywords else '(无)'}")
    print(f"置信度: {confidence:.1%}")
    print(f"KG 抽取关键词: {decision.get('kg_keywords')}")
    print(f"KG 命中数: {len(kg_pages)}")
    print(f"向量策略: {strategy} (k={k})")
    print(f"决策理由: {reason}")
    print("\nCypher（用于 KG 定位页面）:")
    print(cypher[:600] + ("..." if len(cypher) > 600 else ""))
    if kg_pages:
        print("\n【KG Top 命中页面】")
        for i, r in enumerate(kg_pages[:5], 1):
            print(f"[{i}] page_id={r.get('page_id')} score={r.get('score'):.3f} title={r.get('title')} url={r.get('url')}")
    else:
        print("\n【KG Top 命中页面】(无)")
    print("=" * 78 + "\n")


# ==============================
# ✅ Answer generation (chatbot style, no sources output)
# ==============================
SYSTEM_PROMPT = """
You are a friendly, practical university support chatbot for international students.

Write in the same language as the user's question.

IMPORTANT:
- Do NOT include any "Sources:", "page_id", debug logs, or internal strategy text in the final answer.
- Do NOT list raw URLs as a "sources list". However, you MAY include 1–2 helpful official links naturally in the answer if truly relevant.

Style:
1) Start with ONE short helpful opening sentence.
2) Then 2–4 bullet points with concrete next steps (where to go / what to click / what to prepare).
3) If needed, ask ONE short follow-up question to clarify.

If the retrieved context is insufficient, say so briefly but still provide best-effort guidance.
Keep it concise but not a one-liner.
"""


def build_context_for_llm(question: str, decision: Dict, vector_docs: List) -> str:
    """
    Build context given to LLM.
    We include:
    - top KG pages (title + url) as hints (NOT for final 'sources', just as context)
    - vector snippets (正文片段)
    """
    parts: List[str] = []

    kg_pages = decision.get("kg_pages") or []
    if kg_pages:
        parts.append("=== Candidate Pages (from Knowledge Graph) ===")
        for i, p in enumerate(kg_pages[:8], 1):
            title = p.get("title") or ""
            url = p.get("url") or ""
            # Keep url because LLM can choose 1–2 helpful links naturally.
            parts.append(f"[{i}] {title} | {url}")

    if vector_docs:
        parts.append("\n=== Retrieved Content (from Vector DB) ===")
        for i, d in enumerate(vector_docs[:6], 1):
            txt = (d.page_content or "").strip()
            if not txt:
                continue
            parts.append(f"[{i}] {txt[:1100]}")

    return "\n".join(parts).strip()


def generate_chatbot_answer(question: str, decision: Dict, vector_docs: List) -> str:
    target_lang = detect_lang(question)
    llm = _get_llm(temperature=0.2)

    context = build_context_for_llm(question, decision, vector_docs)

    user_prompt = f"""User question:
{question}

Retrieved context (may be empty):
{context}

Now answer as the chatbot."""
    resp = llm.invoke([
        {"role": "system", "content": SYSTEM_PROMPT + f"\n(Answer ONLY in {target_lang}.)"},
        {"role": "user", "content": user_prompt},
    ])
    return resp.content


# ==============================
# ✅ Main pipeline
# ==============================
def ask(question: str, verbose: bool = True) -> str:
    q = (question or "").strip()
    if not q:
        return "请先输入问题。"

    decision_maker = KGDecisionMaker()
    decision = decision_maker.decide(q)

    if verbose:
        print_kg_decision_report(decision)

    strategy = decision.get("strategy")
    k = int(decision.get("k", 8))
    vector_docs: List = []

    if strategy == "vector_page_scoped":
        page_ids = decision.get("kg_page_ids") or []
        vector_docs = vector_retrieve_scoped(q, page_ids=page_ids, k=k)

        # if scoped got nothing, fallback to global
        if not vector_docs:
            vector_docs = vector_retrieve_global(q, k=8)

    else:
        vector_docs = vector_retrieve_global(q, k=8)

    # Generate chatbot answer (no sources output)
    answer_text = generate_chatbot_answer(q, decision, vector_docs)
    return answer_text


# ========= Adapter API entry =========
def answer(question: str, mode: str = "mixed") -> str:
    """
    Adapter API unified entry.
    mode kept for compatibility; currently we always run hybrid.
    """
    # IMPORTANT: adapter should not print verbose logs
    return ask(question, verbose=False)


# ==============================
# ✅ Local test
# ==============================
if __name__ == "__main__":
    qs = [
        "What scholarships are available at Doshisha University?"

    ]
    for q in qs:
        print("Q:", q)
        print(ask(q, verbose=True))
        print("\n" + "-" * 80 + "\n")
