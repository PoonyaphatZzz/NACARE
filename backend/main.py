"""NACARE Shared Backend API for Website, LINE Chatbot, and future Mobile App."""

import io
import json
import os
import sqlite3
import uuid
from pathlib import Path
from typing import Any

import numpy as np
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel

from line_bot import (
    build_diagnosis_flex,
    build_diseases_carousel,
    build_guide_flex,
    build_seasons_carousel,
    default_quick_reply,
    fetch_line_image,
    reply_line_messages,
    verify_line_signature,
)

ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = Path(__file__).resolve().parent
WEIGHTS_PATH = ROOT / "ml" / "weights" / "nacare_cls.pt"
PROTO_PATH = ROOT / "ml" / "weights" / "prototypes.pt"
ONNX_PATH = ROOT / "ml" / "weights" / "nacare_cls.onnx"
PROTO_JSON_PATH = ROOT / "ml" / "weights" / "prototypes.json"
CLASS_NAMES_PATH = ROOT / "ml" / "weights" / "class_names.json"
KB_PATH = BACKEND_DIR / "knowledge_base.json"
DB_PATH = BACKEND_DIR / "nacare.db"
FEEDBACK_IMG_DIR = BACKEND_DIR / "feedback_images"

ENV_PATH = BACKEND_DIR / ".env"
if not ENV_PATH.exists() and (BACKEND_DIR / ".env.example").exists():
    ENV_PATH.write_text((BACKEND_DIR / ".env.example").read_text(encoding="utf-8"), encoding="utf-8")
load_dotenv(ENV_PATH)

KB: dict[str, Any] = json.loads(KB_PATH.read_text(encoding="utf-8"))
DISEASES: dict[str, dict[str, Any]] = KB["diseases"]
SEASONS: list[dict[str, Any]] = KB["seasons"]

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def preprocess_rgb(rgb: Image.Image) -> np.ndarray:
    resized = rgb.resize((224, 224), Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    arr = (arr - MEAN) / STD
    return np.transpose(arr, (2, 0, 1))[None, ...]


def softmax_np(logits: np.ndarray) -> np.ndarray:
    e = np.exp(logits - np.max(logits))
    return e / e.sum()


def init_db() -> None:
    FEEDBACK_IMG_DIR.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS feedback (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                predicted_id TEXT NOT NULL,
                is_correct INTEGER NOT NULL,
                suggested_id TEXT,
                image_path TEXT
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS line_sessions (
                user_id TEXT PRIMARY KEY,
                last_disease_id TEXT,
                updated_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
            """
        )


def load_classifier():
    # Prefer lightweight ONNX Runtime when installed (ideal for 512 MB free cloud hosts)
    if ONNX_PATH.exists() and CLASS_NAMES_PATH.exists():
        try:
            import onnxruntime as ort
            sess = ort.InferenceSession(str(ONNX_PATH), providers=["CPUExecutionProvider"])
            classes = json.loads(CLASS_NAMES_PATH.read_text(encoding="utf-8"))
            protos = None
            thresh = 0.52
            if PROTO_JSON_PATH.exists():
                pdata = json.loads(PROTO_JSON_PATH.read_text(encoding="utf-8"))
                protos = np.array(pdata["prototypes"], dtype=np.float32)
                thresh = float(pdata.get("threshold", 0.52))
            return ("onnx", sess), classes, protos, thresh
        except ImportError:
            pass

    if not WEIGHTS_PATH.exists():
        return None, [], None, 0.52

    import torch
    import torch.nn as nn
    from torchvision import models

    ckpt = torch.load(WEIGHTS_PATH, map_location="cpu", weights_only=True)
    classes: list[str] = ckpt["classes"]
    model = models.mobilenet_v3_large(weights=None)
    model.classifier[3] = nn.Linear(model.classifier[3].in_features, len(classes))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    protos = None
    thresh = 0.52
    if PROTO_PATH.exists():
        p_ckpt = torch.load(PROTO_PATH, map_location="cpu", weights_only=True)
        protos = p_ckpt["prototypes"].numpy()
    return ("torch", model), classes, protos, thresh


init_db()
MODEL, CLASS_NAMES, PROTOTYPES, OOD_THRESH = load_classifier()


def get_gemini_client():
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        return None
    from google import genai
    return genai.Client(api_key=api_key)


def predict_local(image_bytes: bytes) -> dict[str, Any]:
    if MODEL is None:
        raise HTTPException(status_code=503, detail="Model weights not found")
    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            rgb = img.convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(status_code=400, detail="ไฟล์ที่อัปโหลดไม่ใช่รูปภาพที่รองรับ") from exc

    inp = preprocess_rgb(rgb)
    backend_kind, engine = MODEL
    if backend_kind == "onnx":
        logits, emb = engine.run(["logits", "embedding"], {"image": inp})
        probs = softmax_np(logits[0])
        ood_sim = float((emb @ PROTOTYPES.T).max()) if PROTOTYPES is not None else 1.0
    else:
        import torch
        import torch.nn.functional as F
        tensor = torch.from_numpy(inp)
        with torch.no_grad():
            feats = engine.features(tensor)
            pooled = engine.avgpool(feats).flatten(1)
            logits = engine.classifier(pooled)
            probs = torch.softmax(logits, dim=1)[0].numpy()
            ood_sim = 1.0
            if PROTOTYPES is not None:
                emb = F.normalize(pooled, dim=1).numpy()
                ood_sim = float((emb @ PROTOTYPES.T).max())

    ranked = sorted(
        ((CLASS_NAMES[i], float(probs[i]) * 100.0) for i in range(len(CLASS_NAMES))),
        key=lambda x: x[1],
        reverse=True,
    )
    top_id, top_conf = ranked[0]
    is_custard = ood_sim >= OOD_THRESH
    return {
        "is_custard_apple": is_custard,
        "ood_sim": round(ood_sim, 3),
        "disease_id": top_id,
        "confidence_pct": round(top_conf, 2),
        "low_confidence": top_conf < 65.0,
        "top_predictions": [{"disease_id": k, "confidence_pct": round(v, 2)} for k, v in ranked[:3]],
    }


def gemini_verify_image(image_bytes: bytes) -> dict[str, Any] | None:
    client = get_gemini_client()
    if client is None:
        return None
    try:
        from google.genai import types
        valid_keys = list(DISEASES.keys())
        prompt = (
            "คุณคือผู้เชี่ยวชาญโรคน้อยหน่า (Custard Apple / Sugar Apple)\n"
            f"ดูภาพนี้แล้วตอบเป็น JSON เท่านั้น: {{\"is_custard_apple\": true/false, \"disease_id\": หนึ่งใน {valid_keys} หรือ \"Unknown\", \"note_th\": \"คำอธิบายสั้นๆ 1 ประโยคสำหรับเกษตรกร\"}}"
        )
        resp = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=[
                types.Part.from_bytes(data=image_bytes, mime_type="image/jpeg"),
                prompt,
            ],
            config=types.GenerateContentConfig(response_mime_type="application/json"),
        )
        data = json.loads(resp.text)
        if isinstance(data, list) and data:
            data = data[0]
        return data if isinstance(data, dict) else None
    except Exception as exc:
        print(f"GEMINI_VISION_ERROR: {exc}", flush=True)
        return None


def answer_farmer_question(question: str, disease_id: str | None = None, lang: str = "th") -> str:
    d = DISEASES.get(disease_id) if disease_id else None
    is_en = (lang or "").strip().lower() == "en"
    client = get_gemini_client()
    if client is not None:
        try:
            if is_en:
                unit_en = (
                    "g" if d and d.get("unit") == "กรัม"
                    else ("ml" if d and d.get("unit") == "มล." else (d.get("unit", "") if d else ""))
                )
                pre_harvest_en = str(d.get("pre_harvest_days", "")).replace("วัน", "days").strip() if d else ""
                dose_ctx = (
                    f", standard mix rate: {d['dose_per_20l']} {unit_en} per 20L water (or {d['dose_per_20l'] * 10} {unit_en} per 200L water), pre-harvest interval: {pre_harvest_en}"
                    if d and d.get("dose_per_20l", 0) > 0
                    else ""
                )
                ctx = f"Context: The farmer recently detected '{d['id']}' (recommended product: {d['drug_name']}, symptoms: {d['symptoms']}{dose_ctx})\n" if d else ""
                prompt = (
                    "You are 'Nong Na', NACARE's custard apple orchard care assistant. "
                    "Reply warmly, politely, and concisely (2-5 lines) in simple, easy-to-read English. "
                    "Address the user naturally as 'you'. Use the exact dosage and pre-harvest interval from the context if provided.\n"
                    f"{ctx}Farmer's question: {question}"
                )
            else:
                dose_ctx = (
                    f", อัตราผสมมาตรฐาน: {d['dose_per_20l']} {d['unit']} ต่อน้ำ 20 ลิตร (หรือ {d['dose_per_20l'] * 10} {d['unit']} ต่อน้ำ 200 ลิตร), หยุดพ่นก่อนเก็บ: {d['pre_harvest_days']}"
                    if d and d.get("dose_per_20l", 0) > 0
                    else ""
                )
                ctx = f"บริบท: เกษตรกรเพิ่งตรวจพบ '{d['th']}' (ยาแนะนำ: {d['drug_name']}, อาการ: {d['symptoms']}{dose_ctx})\n" if d else ""
                prompt = (
                    "คุณคือ 'น้องหน่า' ผู้ช่วยดูแลสวนน้อยหน่าของ NACARE พูดคุยสุภาพ เป็นกันเอง อบอุ่น อ่านเข้าใจง่าย ตอบกระชับ 2-5 บรรทัด ไม่แข็งทื่อ\n"
                    "ข้อกำหนดการเรียกผู้ใช้: ห้ามเรียกผู้ใช้ว่า คุณลุง คุณป้า คุณพ่อ คุณแม่ หรือคุณพี่ โดยเด็ดขาด ให้ใช้คำว่า 'คุณ' หรือใช้ภาษาไทยที่สุภาพเป็นกลางโดยไม่เดาอายุผู้ใช้\n"
                    f"{ctx}ข้อความจากเกษตรกร: {question}"
                )
            resp = client.models.generate_content(model="gemini-3.5-flash-lite", contents=prompt)
            if resp.text:
                return resp.text.strip()
        except Exception as exc:
            print(f"GEMINI_CHAT_ERROR: {exc}", flush=True)

    if is_en:
        q_lower = question.lower()
        if d:
            unit_en = (
                "g" if d.get("unit") == "กรัม"
                else ("ml" if d.get("unit") == "มล." else d.get("unit", ""))
            )
            pre_harvest_en = str(d.get("pre_harvest_days", "")).replace("วัน", "days").strip()
            if "200" in question and d.get("dose_per_20l", 0) > 0:
                dose_200 = d["dose_per_20l"] * 10
                return f"For a 200L tank ({d['id']}): mix about {dose_200} {unit_en} of {d['drug_name']} in 200L of water."
            if "rain" in q_lower or "wet" in q_lower or "ฝน" in question:
                return f"For {d['id']}: during frequent rain, add a spreader-sticker so the spray adheres well, and spray in the morning when there are at least 3-4 sunny hours before rain."
            if "harvest" in q_lower or "pick" in q_lower or "เก็บ" in question:
                return f"For {d['id']}: stop spraying chemical treatments at least {pre_harvest_en} before harvest. If harvest is near, prune/wipe affected parts or use biological controls instead."
            if "prevent" in q_lower or "ป้องกัน" in question:
                return f"To help prevent {d['id']}: keep the canopy pruned for good airflow, remove infected fruit or branches, and reduce excess moisture."
            if d.get("dose_per_20l", 0) > 0:
                return f"For {d['id']}: apply {d['drug_name']} at {d['dose_per_20l']} {unit_en} per 20L of water, and stop spraying {pre_harvest_en} before harvest."
            return f"For {d['id']}: keep the orchard clean and well-ventilated, and monitor leaves and fruit regularly."
        return "You can upload a photo of your custard apple leaf or fruit for diagnosis, or ask me about any disease and orchard care."

    if d:
        if "200" in question and d.get("dose_per_20l", 0) > 0:
            dose_200 = d["dose_per_20l"] * 10
            return f"สำหรับถัง 200 ลิตร ({d['short_th']}): ใช้ {d['drug_name']} ประมาณ {dose_200} {d['unit']} ต่อน้ำ 200 ลิตรครับ"
        if "ฝน" in question:
            return f"สำหรับ {d['short_th']}: หากฝนตกบ่อยควรผสมสารจับใบช่วยให้ยาเกาะผิว และเลือกพ่นช่วงเช้าที่แดดออกอย่างน้อย 3-4 ชั่วโมงก่อนฝนตกครับ"
        if "เก็บ" in question or "ใกล้เก็บ" in question:
            return f"สำหรับ {d['short_th']}: ควรหยุดพ่นสารเคมีก่อนเก็บเกี่ยวอย่างน้อย {d['pre_harvest_days']} ครับ หากใกล้เก็บแล้วแนะนำใช้การตัดแต่ง/เช็ดล้างหรือสารชีวภัณฑ์แทนครับ"
        if "ป้องกัน" in question:
            return f"วิธีป้องกัน {d['short_th']}: {d['prevention']}"
        return f"สำหรับ {d['short_th']}: {d['treatment']}"
    return "สามารถส่งรูปใบหรือผลน้อยหน่าเข้ามาให้ตรวจได้เลยครับ หรือถามชื่อโรคและวิธีดูแลสวนเพิ่มเติมได้ครับ"


app = FastAPI(title="NACARE API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/", include_in_schema=False)
def root_redirect():
    return RedirectResponse(url="/web/")


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "model_loaded": MODEL is not None,
        "classes": CLASS_NAMES,
        "gemini_configured": bool(os.getenv("GEMINI_API_KEY", "").strip()),
        "line_configured": bool(os.getenv("LINE_CHANNEL_SECRET", "").strip() and os.getenv("LINE_CHANNEL_ACCESS_TOKEN", "").strip()),
    }


@app.get("/api/diseases")
def get_diseases():
    return {"diseases": DISEASES, "seasons": SEASONS}


@app.post("/api/predict")
async def predict_endpoint(file: UploadFile = File(...)):
    image_bytes = await file.read()
    local_res = predict_local(image_bytes)
    disease_id = local_res["disease_id"]
    source = "local_model"
    note = None

    if not local_res["is_custard_apple"] or local_res["low_confidence"]:
        g_res = gemini_verify_image(image_bytes)
        if g_res:
            if not g_res.get("is_custard_apple", True):
                return {
                    "is_custard_apple": False,
                    "disease_id": None,
                    "confidence_pct": local_res["confidence_pct"],
                    "low_confidence": True,
                    "source": "gemini_fallback",
                    "note": g_res.get("note_th") or "ภาพนี้ดูเหมือนจะไม่ใช่ใบหรือผลน้อยหน่าครับ รบกวนถ่ายภาพใบหรือผลน้อยหน่าส่งมาใหม่อีกครั้งนะครับ",
                    "disease": None,
                    "top_predictions": local_res["top_predictions"],
                }
            g_id = g_res.get("disease_id")
            if g_id in DISEASES:
                disease_id = g_id
                source = "gemini_fallback"
                note = g_res.get("note_th")
        elif not local_res["is_custard_apple"]:
            return {
                "is_custard_apple": False,
                "disease_id": None,
                "confidence_pct": local_res["confidence_pct"],
                "low_confidence": True,
                "source": "ood_gate",
                "note": "ภาพนี้ดูเหมือนจะไม่ใช่ใบหรือผลน้อยหน่าครับ รบกวนถ่ายภาพใบหรือผลน้อยหน่าให้เห็นชัดๆ แล้วส่งมาใหม่อีกครั้งนะครับ",
                "disease": None,
                "top_predictions": local_res["top_predictions"],
            }

    return {
        "is_custard_apple": True,
        "disease_id": disease_id,
        "confidence_pct": local_res["confidence_pct"],
        "low_confidence": local_res["low_confidence"],
        "source": source,
        "note": note,
        "disease": DISEASES[disease_id],
        "top_predictions": local_res["top_predictions"],
    }


class ChatRequest(BaseModel):
    question: str
    disease_id: str | None = None
    lang: str = "th"


@app.post("/api/chat")
def chat_endpoint(req: ChatRequest):
    lang = "en" if (req.lang or "").strip().lower() == "en" else "th"
    if not req.question.strip():
        raise HTTPException(
            status_code=400,
            detail="Please enter a question" if lang == "en" else "กรุณาพิมพ์คำถาม",
        )
    return {"answer": answer_farmer_question(req.question.strip(), req.disease_id, lang=lang)}


@app.post("/api/feedback")
async def feedback_endpoint(
    predicted_id: str = Form(...),
    is_correct: bool = Form(...),
    suggested_id: str | None = Form(None),
    file: UploadFile | None = File(None),
):
    saved_path = None
    if file is not None:
        raw = await file.read()
        if raw:
            fname = f"{uuid.uuid4().hex}.jpg"
            dest = FEEDBACK_IMG_DIR / fname
            dest.write_bytes(raw)
            saved_path = str(dest.relative_to(BACKEND_DIR))

    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            "INSERT INTO feedback (predicted_id, is_correct, suggested_id, image_path) VALUES (?, ?, ?, ?)",
            (predicted_id, int(is_correct), suggested_id, saved_path),
        )
    return {"status": "saved"}


def _set_line_session(user_id: str, disease_id: str) -> None:
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            INSERT INTO line_sessions (user_id, last_disease_id, updated_at)
            VALUES (?, ?, CURRENT_TIMESTAMP)
            ON CONFLICT(user_id) DO UPDATE SET last_disease_id = excluded.last_disease_id, updated_at = CURRENT_TIMESTAMP
            """,
            (user_id, disease_id),
        )


def _get_line_session(user_id: str) -> str | None:
    with sqlite3.connect(DB_PATH) as conn:
        row = conn.execute("SELECT last_disease_id FROM line_sessions WHERE user_id = ?", (user_id,)).fetchone()
        return row[0] if row else None


@app.post("/webhook/line")
async def line_webhook(request: Request):
    body = await request.body()
    secret = os.getenv("LINE_CHANNEL_SECRET", "").strip()
    token = os.getenv("LINE_CHANNEL_ACCESS_TOKEN", "").strip()
    signature = request.headers.get("x-line-signature", "")

    if secret and not verify_line_signature(body, signature, secret):
        raise HTTPException(status_code=400, detail="Invalid LINE signature")

    payload = json.loads(body.decode("utf-8"))
    base_url = str(request.base_url).rstrip("/")

    for event in payload.get("events", []):
        reply_token = event.get("replyToken")
        user_id = event.get("source", {}).get("userId", "anonymous")
        if not reply_token or event.get("type") != "message":
            continue

        msg = event.get("message", {})
        msg_type = msg.get("type")
        replies: list[dict[str, Any]] = []

        if msg_type == "image" and token:
            img_bytes = await fetch_line_image(msg["id"], token)
            local_res = predict_local(img_bytes)
            d_id = local_res["disease_id"]
            note = None
            if not local_res["is_custard_apple"] or local_res["low_confidence"]:
                g_res = gemini_verify_image(img_bytes)
                if g_res and not g_res.get("is_custard_apple", True):
                    replies.append({
                        "type": "text",
                        "text": "ภาพนี้ดูเหมือนจะไม่ใช่ใบหรือผลน้อยหน่าครับ รบกวนถ่ายภาพใบหรือผลน้อยหน่าให้เห็นชัดๆ แล้วส่งมาใหม่อีกครั้งนะครับ",
                        "quickReply": default_quick_reply(),
                    })
                elif g_res and g_res.get("disease_id") in DISEASES:
                    d_id = g_res["disease_id"]
                    note = g_res.get("note_th")
                elif not local_res["is_custard_apple"]:
                    replies.append({
                        "type": "text",
                        "text": "ภาพนี้ดูเหมือนจะไม่ใช่ใบหรือผลน้อยหน่าครับ รบกวนถ่ายภาพใบหรือผลน้อยหน่าให้เห็นชัดๆ แล้วส่งมาใหม่อีกครั้งนะครับ",
                        "quickReply": default_quick_reply(),
                    })
                else:
                    note = "ภาพอาจไม่ชัด 100% หากไม่แน่ใจลองถ่ายใกล้รอยโรคเพิ่มอีกมุมนะครับ"

            if not replies:
                _set_line_session(user_id, d_id)
                replies.append(build_diagnosis_flex(DISEASES[d_id], local_res["confidence_pct"], note))

        elif msg_type == "text":
            text = (msg.get("text") or "").strip()
            if "วิธีใช้" in text or "ข้อแนะนำ" in text:
                replies.append(build_guide_flex())
            elif "ตรวจสอบโรค" in text:
                replies.append({
                    "type": "text",
                    "text": "ส่งรูปใบหรือผลน้อยหน่าเข้ามาในแชทนี้ได้เลยครับ กดปุ่ม 'ถ่ายรูปตรวจโรค' ด้านล่างได้ทันทีครับ",
                    "quickReply": default_quick_reply(),
                })
            elif "โรคในน้อยหน่า" in text or "7 โรค" in text:
                replies.append(build_diseases_carousel(DISEASES, base_url=base_url))
            elif "ฤดู" in text or "ความเสี่ยง" in text:
                replies.append(build_seasons_carousel(SEASONS, DISEASES))
            elif text.startswith("วิธีรักษา "):
                target = text.replace("วิธีรักษา ", "", 1).strip()
                if target in DISEASES:
                    _set_line_session(user_id, target)
                    replies.append(build_diagnosis_flex(DISEASES[target], 100.0))
            if not replies:
                matched_id = next((k for k in DISEASES if k in text), None) or _get_line_session(user_id)
                ans = answer_farmer_question(text, matched_id)
                replies.append({"type": "text", "text": ans, "quickReply": default_quick_reply()})

        if replies and token:
            await reply_line_messages(reply_token, replies, token)

    return {"status": "ok"}


if (ROOT / "web").exists():
    app.mount("/web", StaticFiles(directory=ROOT / "web", html=True), name="web")
if (ROOT / "Dataset_Clean").exists():
    app.mount("/Dataset_Clean", StaticFiles(directory=ROOT / "Dataset_Clean"), name="dataset")
