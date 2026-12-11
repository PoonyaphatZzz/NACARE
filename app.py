"""Hugging Face Spaces (Gradio + ZeroGPU) entrypoint mounting NACARE FastAPI + Website + LINE Webhook."""

import os
import sys
from pathlib import Path

import gradio as gr
import spaces
import uvicorn

ROOT = Path(__file__).resolve().parent
BACKEND_DIR = ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import main  # noqa: E402


@spaces.GPU
def warmup():
    return "NACARE AI Ready"


with gr.Blocks(title="NACARE") as demo:
    gr.Markdown("# 🍏 NACARE — ระบบตรวจวินิจฉัยโรคน้อยหน่า\nเปิดหน้าเว็บหลักได้ที่ [/web/](/web/)")
    btn = gr.Button("Check AI Status")
    out = gr.Textbox(label="Status")
    btn.click(fn=warmup, outputs=out)

app = gr.mount_gradio_app(main.app, demo, path="/gradio")

if __name__ == "__main__":
    port = int(os.getenv("GRADIO_SERVER_PORT", "7861"))
    uvicorn.run(app, host="0.0.0.0", port=port)
