# stats_app.py — Chat & Feedback Logs Viewer

import gradio as gr
import pandas as pd
import os

CHAT_LOG = "chat_logs.csv"
FEEDBACK_LOG = "feedback_logs.csv"

def load_data():
    chat_df = pd.read_csv(CHAT_LOG) if os.path.exists(CHAT_LOG) else pd.DataFrame()
    fb_df = pd.read_csv(FEEDBACK_LOG) if os.path.exists(FEEDBACK_LOG) else pd.DataFrame()
    return chat_df, fb_df

def summary_view():
    chat_df, fb_df = load_data()
    if chat_df.empty:
        return "No chat logs found.", None, None

    summary = f"""
    **Chat sessions:** {chat_df['session_id'].nunique()}  
    **Total messages:** {len(chat_df)}  
    **Avg latency:** {chat_df['latency_ms'].mean():.1f} ms  
    **Feedback count:** {len(fb_df) if not fb_df.empty else 0}
    """
    return summary, chat_df, fb_df

with gr.Blocks(title="Chat Stats", css=".gradio-container {max-width:960px;margin:auto;}") as demo:
    gr.Markdown("## Multilingual Support Chat — Statistics Dashboard")
    reload_btn = gr.Button(" Reload latest logs")
    summary_md = gr.Markdown()
    chat_table = gr.Dataframe(headers=["time","session_id","lang","user","reply","latency_ms","error"])
    fb_table = gr.Dataframe(headers=["time","session_id","target_index","type","note"])

    reload_btn.click(fn=summary_view, inputs=None, outputs=[summary_md, chat_table, fb_table])
    demo.load(fn=summary_view, inputs=None, outputs=[summary_md, chat_table, fb_table])

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7861)
