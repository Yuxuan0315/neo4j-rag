import chainlit as cl
from adapter_api import answer_fn, normalize_rag_output

import csv
import os
import uuid
from datetime import datetime


CHAT_LOG_FILE = "chat_logs.csv"
FEEDBACK_LOG_FILE = "feedback_logs.csv"


# =========================
# CSV 初始化
# =========================
def init_csv():
    if not os.path.exists(CHAT_LOG_FILE):
        with open(CHAT_LOG_FILE, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow([
                "timestamp",
                "session_id",
                "message_id",
                "user_question",
                "full_question",
                "assistant_reply",
                "mode",
                "sources"
            ])

    if not os.path.exists(FEEDBACK_LOG_FILE):
        with open(FEEDBACK_LOG_FILE, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow([
                "timestamp",
                "session_id",
                "message_id",
                "rating",
                "user_question",
                "assistant_reply"
            ])


# =========================
# 保存聊天记录
# =========================
def save_chat_log(
    session_id,
    message_id,
    user_question,
    full_question,
    reply,
    mode,
    sources
):
    with open(CHAT_LOG_FILE, "a", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow([
            datetime.now().isoformat(timespec="seconds"),
            session_id,
            message_id,
            user_question,
            full_question,
            reply,
            mode,
            str(sources)
        ])


# =========================
# 保存评价记录
# =========================
def save_feedback_log(
    session_id,
    message_id,
    rating,
    user_question,
    reply
):
    with open(FEEDBACK_LOG_FILE, "a", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow([
            datetime.now().isoformat(timespec="seconds"),
            session_id,
            message_id,
            rating,
            user_question,
            reply
        ])


# =========================
# 根据历史对话补全追问
# =========================
def build_full_question(user_question, history):
    if not history:
        return user_question

    context_text = ""

    # 只取最近 2 轮，防止太长
    for h in history[-2:]:
        context_text += f"用户：{h['user']}\n"
        context_text += f"助手：{h['assistant']}\n\n"

    full_question = f"""
    Please answer the user's latest question based on the conversation context below.

    Conversation History:
    {context_text}

    Latest User Question:
    {user_question}

    Instructions:
    - Understand follow-up questions using the conversation history.
    - Maintain conversational continuity.
    - Always answer in the same language as the user's latest question.
    - Do not explain the context interpretation process.
    """

    return full_question


# =========================
# 会话开始
# =========================
@cl.on_chat_start
async def start():
    init_csv()

    session_id = str(uuid.uuid4())

    cl.user_session.set("session_id", session_id)
    cl.user_session.set("history", [])
    cl.user_session.set("message_store", {})

    await cl.Message(
        content="Hi there! I’m here to help you with questions about Doshisha University, student life, scholarships, campus facilities, and daily life in Japan. Feel free to ask me anything!"
    ).send()


# =========================
# 用户发送消息
# =========================
@cl.on_message
async def main(message: cl.Message):
    user_question = message.content.strip()

    if not user_question:
        await cl.Message(content="请先输入消息。").send()
        return

    session_id = cl.user_session.get("session_id")
    history = cl.user_session.get("history", [])
    message_store = cl.user_session.get("message_store", {})

    full_question = build_full_question(user_question, history)

    try:
        # 调用你原来的 RAG 后端
        rag_out = answer_fn(user_question, mode="mixed")

        # 整理回答和 sources
        reply, sources = normalize_rag_output(rag_out)

        message_id = str(uuid.uuid4())

        # 评价按钮
        actions = [
            cl.Action(
                name="helpful",
                payload={"message_id": message_id},
                label="👍 Helpful"
            ),
            cl.Action(
                name="not_helpful",
                payload={"message_id": message_id},
                label="👎 Not helpful"
            )
        ]

        # 发送回答
        await cl.Message(
            content=reply,
            actions=actions
        ).send()

        # 保存聊天日志
        save_chat_log(
            session_id=session_id,
            message_id=message_id,
            user_question=user_question,
            full_question=full_question,
            reply=reply,
            mode="mixed",
            sources=sources
        )

        # 保存本条消息，给评价按钮用
        message_store[message_id] = {
            "user_question": user_question,
            "assistant_reply": reply
        }
        cl.user_session.set("message_store", message_store)

        # 保存对话历史，用于连续追问
        history.append({
            "user": user_question,
            "assistant": reply
        })

        # 最多保留最近 5 轮
        cl.user_session.set("history", history[-5:])

    except Exception as e:
        await cl.Message(
            content=f"后端出错了：{str(e)}"
        ).send()


# =========================
# Helpful 按钮
# =========================
@cl.action_callback("helpful")
async def on_helpful(action: cl.Action):
    session_id = cl.user_session.get("session_id")
    message_store = cl.user_session.get("message_store", {})

    message_id = action.payload.get("message_id")
    item = message_store.get(message_id)

    if item:
        save_feedback_log(
            session_id=session_id,
            message_id=message_id,
            rating="helpful",
            user_question=item["user_question"],
            reply=item["assistant_reply"]
        )

    try:
        await action.remove()
    except Exception:
        pass

    await cl.Message(content="评价已记录：Helpful。").send()


# =========================
# Not helpful 按钮
# =========================
@cl.action_callback("not_helpful")
async def on_not_helpful(action: cl.Action):
    session_id = cl.user_session.get("session_id")
    message_store = cl.user_session.get("message_store", {})

    message_id = action.payload.get("message_id")
    item = message_store.get(message_id)

    if item:
        save_feedback_log(
            session_id=session_id,
            message_id=message_id,
            rating="not_helpful",
            user_question=item["user_question"],
            reply=item["assistant_reply"]
        )

    try:
        await action.remove()
    except Exception:
        pass

    await cl.Message(content="评价已记录：Not helpful。").send()