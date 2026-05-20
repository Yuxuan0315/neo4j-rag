# adapter_api.py
import os
import runpy
import re
from typing import Optional, Any, Dict, List, Tuple, Union

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from fastapi.responses import JSONResponse


# ======================
# ===== 配置 =====
# ======================
# ✅ 改成你的真实 rag 文件路径（必须存在）
RAG_CORE_PATH = os.environ.get(
    "RAG_CORE_PATH",
    r"D:\WORK\neo4j\chroma_db_v2_pageid\hybird_rag_2.py"   # ←←← 按你实际文件改
)

# 是否对前端隐藏 sources（默认隐藏）
HIDE_SOURCES_IN_REPLY = os.environ.get("HIDE_SOURCES_IN_REPLY", "1") == "1"


# ======================
# ===== 工具函数 =====
# ======================
def strip_sources_block(text: str) -> str:
    """
    去掉回答末尾的 Sources block（如果 rag 把 sources 直接拼进了 reply 字符串）
    支持：
      - "\nSources:\n..."
      - "\nSource:\n..."
      - "\nSources: ..."（同一行）
    """
    if not text:
        return text

    # 先找标准块：换行 + Sources:
    m = re.search(r"\n\s*(Sources?|SOURCES?)\s*:\s*\n", text)
    if m:
        return text[:m.start()].rstrip()

    # 再找同一行：换行 + Sources:
    m2 = re.search(r"\n\s*(Sources?|SOURCES?)\s*:\s*", text)
    if m2:
        return text[:m2.start()].rstrip()

    return text.strip()


def normalize_rag_output(rag_out: Any) -> Tuple[str, List[Dict[str, Any]]]:
    """
    统一把 rag 输出规范化为：
      (reply_text, sources_list)

    兼容：
      1) rag_out 是 str
      2) rag_out 是 dict: {"reply": "...", "sources": [...]}
      3) rag_out 是 dict: {"answer": "...", "sources": [...]}
    """
    reply = ""
    sources: List[Dict[str, Any]] = []

    if isinstance(rag_out, dict):
        # 常见 key 兼容
        reply = rag_out.get("reply") or rag_out.get("answer") or rag_out.get("text") or ""
        src = rag_out.get("sources") or rag_out.get("source") or []
        if isinstance(src, list):
            # 统一成 list[dict]
            norm = []
            for x in src:
                if isinstance(x, dict):
                    norm.append(x)
                else:
                    norm.append({"value": str(x)})
            sources = norm
        else:
            # 单个 sources
            sources = [{"value": str(src)}] if src else []

    else:
        # str / 其他类型
        reply = str(rag_out) if rag_out is not None else ""

    # 如果 reply 里带了 "Sources:" 文本块，先剥离（前端只看纯回答）
    reply_clean = strip_sources_block(reply)

    return reply_clean, sources


# ======================
# ===== 载入 RAG 核心 =====
# ======================
if not os.path.exists(RAG_CORE_PATH):
    raise FileNotFoundError(f"RAG_CORE_PATH not found: {RAG_CORE_PATH}")

rag_ns = runpy.run_path(RAG_CORE_PATH, run_name="rag_core")

if "answer" not in rag_ns or not callable(rag_ns["answer"]):
    raise RuntimeError(f"在 {RAG_CORE_PATH} 没找到可调用的 answer() 函数")

answer_fn = rag_ns["answer"]  # answer(question, mode="mixed")


# ======================
# ===== FastAPI 应用 =====
# ======================
app = FastAPI(title="RAG Adapter API", version="1.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_credentials=True,
    allow_methods=["*"], allow_headers=["*"],
)


class ChatReq(BaseModel):
    message: str
    mode: Optional[str] = "mixed"      # "mixed" | "txt" | "all"
    session_id: Optional[str] = None   # 预留：将来做会话可用
    include_sources: Optional[bool] = False  # ✅ 前端可选择要不要 sources（默认不要）


@app.get("/api/health")
async def health():
    return {"ok": True, "rag_core": RAG_CORE_PATH}


@app.post("/api/chat")
async def chat(req: ChatReq):
    q = (req.message or "").strip()
    if not q:
        return JSONResponse({"reply": "请先输入消息~"}, status_code=200)

    try:
        rag_out = answer_fn(q, mode=req.mode or "mixed")

        reply, sources = normalize_rag_output(rag_out)

        # ✅ 默认不把 sources 拼到 reply 里
        payload: Dict[str, Any] = {"reply": reply}

        # ✅ 只有显式请求才返回 sources（结构化）
        if req.include_sources:
            payload["sources"] = sources

        return JSONResponse(payload, status_code=200)

    except Exception as e:
        # 给前端的错误信息不要太长，但 detail 留着排查
        return JSONResponse(
            {"error": "RAG_PIPELINE_ERROR", "detail": str(e)},
            status_code=500
        )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("adapter_api:app", host="127.0.0.1", port=8000, reload=True)