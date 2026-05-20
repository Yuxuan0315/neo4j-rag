
import os, csv, uuid, time
from datetime import datetime
from typing import List, Dict, Any, Optional
import requests
import gradio as gr
import gradio as gr
import sys
print("PYTHON:", sys.executable)
print("GRADIO:", gr.__version__)
print("GRADIO PATH:", gr.__file__)
# ===== Config =====
BACKEND_URL   = "http://127.0.0.1:8000/api/chat"
CHAT_CSV      = "chat_logs.csv"
FEEDBACK_CSV  = "feedback_logs.csv"

def _ensure_csv(path: str, headers: list[str]):
    if not os.path.exists(path):
        with open(path, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(headers)

_ensure_csv(CHAT_CSV,     ["time","session_id","lang","user","reply","latency_ms","error"])
_ensure_csv(FEEDBACK_CSV, ["time","session_id","target_index","type","note"])

# ===== Backend call (never raise to UI) =====
def call_backend(message: str, lang: str, sid: str) -> str:
    try:
        t0 = time.time()
        r = requests.post(BACKEND_URL, json={"message": message, "mode": "mixed"}, timeout=30)
        latency = round((time.time()-t0)*1000, 2)
        data = r.json()
        reply = data.get("reply") or data.get("error") or "(no reply)"
        err = "" if data.get("reply") else (data.get("error") or "")
    except Exception as e:
        latency, reply, err = 0.0, f"⚠️ Cannot reach backend: {e}", str(e)

    try:
        with open(CHAT_CSV, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                sid or "-", lang, message, reply, latency, err
            ])
    except Exception:
        pass
    return reply

# ===== UI =====
with gr.Blocks(title="Multilingual Support Chat", fill_height=True) as demo:
    gr.Markdown("### Multilingual Support Chat")

    # Hidden states
    session_id   = gr.State(value=None)         # string
    selected_idx = gr.State(value=None)         # int (for legacy inline feedback if needed)
    ended_state  = gr.State(value=False)        # whether session ended and rating is shown

    with gr.Row():
        lang_select = gr.Dropdown(
            label="Language (for log record only)",
            choices=["auto","en","ja","zh"], value="auto", scale=1
        )
        end_btn   = gr.Button("End Chat", variant="stop", scale=0)
        resume_btn= gr.Button("Resume", variant="secondary", visible=False, scale=0)

    chatbot = gr.Chatbot(label="Chat", height=480, type="messages")
    user_box = gr.Textbox(label=None, placeholder="Your message…", autofocus=True)
    send_btn = gr.Button("Send", variant="primary")

    # --- Rating area (hidden until 'End Chat') ---
    rating_info = gr.Markdown(visible=False)
    rating_stars = gr.Radio(choices=["⭐1","⭐2","⭐3","⭐4","⭐5"], label=None, visible=False, interactive=True)
    rating_note  = gr.Textbox(label="Additional comments (optional)", visible=False,
                              placeholder="e.g., helpful details, missing links, tone, accuracy …")
    rating_submit= gr.Button("Submit rating", variant="primary", visible=False)

    # ---- Init session id ----
    import uuid as _uuid
    def init_sid():
        return datetime.now().strftime("S%Y%m%d-%H%M%S-") + _uuid.uuid4().hex[:6]
    demo.load(init_sid, None, [session_id])

    # ---- Send ----
    def on_send(msg: str, lang: str, history: List[Dict[str,Any]], sid: str, ended: bool):
        # If already ended, block input
        if ended:
            return history, gr.update(value=""), gr.update(interactive=False)
        if not msg.strip():
            return history, gr.update(value=""), gr.update()

        reply = call_backend(msg, lang, sid)
        new_hist = (history or []) + [
            {"role": "user", "content": msg},
            {"role": "assistant", "content": reply},
        ]
        return new_hist, gr.update(value=""), gr.update()

    user_box.submit(on_send, [user_box, lang_select, chatbot, session_id, ended_state],
                    [chatbot, user_box, user_box])
    send_btn.click(on_send, [user_box, lang_select, chatbot, session_id, ended_state],
                   [chatbot, user_box, user_box])

    # ---- End Chat: insert rating request bubble + show rating UI ----
    def end_chat(history: List[Dict[str,Any]]):
        # Append assistant bubble asking for rating
        prompt = (
            "Thanks for chatting! Before you leave, could you rate this conversation?\n\n"
            "Please choose a rating below and optionally leave a comment."
        )
        new_hist = (history or []) + [{"role":"assistant","content": prompt}]
        # Show rating widgets & lock input
        return (new_hist,
                True,
                gr.update(visible=True, value="**Rate this conversation**"),
                gr.update(visible=True),  # stars
                gr.update(visible=True),  # note
                gr.update(visible=True),  # submit
                gr.update(interactive=False),  # lock textbox
                gr.update(visible=True),      # show Resume button
               )

    end_btn.click(end_chat, inputs=[chatbot],
                  outputs=[chatbot, ended_state, rating_info, rating_stars, rating_note, rating_submit, user_box, resume_btn])

    # ---- Resume: hide rating UI & unlock input ----
    def resume_chat():
        return (False,
                gr.update(visible=False),
                gr.update(visible=False),
                gr.update(visible=False, value=""),
                gr.update(visible=False),
                gr.update(interactive=True),
                gr.update(visible=False)
               )

    resume_btn.click(resume_chat, inputs=None,
                     outputs=[ended_state, rating_info, rating_stars, rating_note, rating_submit, user_box, resume_btn])

    # ---- Submit rating: write to CSV, keep chat ended ----
    def submit_rating(stars: str | None, note: str, hist: List[Dict[str,Any]], sid: str):
        # target_index: last assistant message (the rating prompt bubble)
        target = None
        for i in range(len(hist)-1, -1, -1):
            if hist[i].get("role") == "assistant":
                target = i
                break
        # write
        try:
            with open(FEEDBACK_CSV, "a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow([
                    datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    sid or "-",
                    target if target is not None else "",
                    (stars or "unrated"),
                    (note or "").strip()
                ])
        except Exception:
            pass
        # replace prompt bubble with a thank-you assistant bubble (optional)
        thanks = "Thank you for your rating! You can close this page now."
        new_hist = hist + [{"role":"assistant","content": thanks}]
        return (new_hist,
                gr.update(visible=False),
                gr.update(visible=False, value=""),
                gr.update(visible=False),
                gr.update(visible=False)
               )

    rating_submit.click(submit_rating,
                        inputs=[rating_stars, rating_note, chatbot, session_id],
                        outputs=[chatbot, rating_info, rating_note, rating_stars, rating_submit])

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860)
