"""NACARE Shared Backend API for Website, LINE Chatbot, and future Mobile App."""

import asyncio
import base64
import contextlib
import functools
import io
import json
import os
import re
import sqlite3
import uuid
from pathlib import Path
from typing import Any

import numpy as np
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel

from line_bot import (
    PHOTO_WARNINGS,
    SIMILAR_FRUIT,
    SIMILAR_FRUIT_HINT,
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


def preprocess_rgb(rgb: Image.Image, side: int = 224) -> np.ndarray:
    resized = rgb.resize((side, side), Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    arr = (arr - MEAN) / STD
    return np.transpose(arr, (2, 0, 1))[None, ...]


def photo_issue(rgb: Image.Image) -> str | None:
    """"dark" or "blurry" when the photo is too poor to trust, else None"""
    # shortcut: cutoffs come from 960 dataset photos (1 false alarm) and synthetic blur/darkening, retune when real farmer photos exist
    gray = np.asarray(ImageOps.contain(rgb, (256, 256)).convert("L"), dtype=float)
    if gray.mean() < 45:
        return "dark"
    edges = gray[1:-1, 1:-1] * 4 - gray[:-2, 1:-1] - gray[2:, 1:-1] - gray[1:-1, :-2] - gray[1:-1, 2:]
    return "blurry" if edges.size and edges.var() < 20 else None


def softmax_np(logits: np.ndarray) -> np.ndarray:
    e = np.exp(logits - np.max(logits))
    return e / e.sum()


def render_heatmap(rgb: Image.Image, coarse: np.ndarray, fine: np.ndarray) -> bytes | None:
    """Keep the parts that influenced the answer bright and dim the rest, as a small JPEG.

    Combining the 7x7 and 14x14 Grad-CAM maps marks a smaller area without losing accuracy (ml/results/README.md)."""
    if coarse.max() <= 0 or fine.max() <= 0:
        return None
    photo = rgb.copy()
    photo.thumbnail((640, 640))
    maps = [np.asarray(Image.fromarray((c / c.max()).astype(np.float32)).resize(photo.size, Image.Resampling.BICUBIC)).clip(0, 1) for c in (coarse, fine)]
    heat = np.sqrt(maps[0] * maps[1])
    if heat.max() <= 0:
        return None
    keep = np.clip((heat / heat.max() - 0.2) / 0.35, 0, 1)[..., None]
    pixels = np.asarray(photo, dtype=np.float32)
    dim = (pixels * 0.35 + pixels.mean(-1, keepdims=True) * 0.65) * 0.42
    buf = io.BytesIO()
    Image.fromarray((pixels * keep + dim * (1 - keep)).astype(np.uint8)).save(buf, "JPEG", quality=85)
    return buf.getvalue()


# shortcut: LINE heatmaps live in memory (last 100, lost on restart), move to storage if old chat images must stay viewable
LINE_HEATMAPS: dict[str, bytes] = {}


def store_line_heatmap(jpeg: bytes) -> str:
    key = uuid.uuid4().hex
    LINE_HEATMAPS[key] = jpeg
    while len(LINE_HEATMAPS) > 100:
        LINE_HEATMAPS.pop(next(iter(LINE_HEATMAPS)))
    return key


def init_db() -> None:
    FEEDBACK_IMG_DIR.mkdir(parents=True, exist_ok=True)
    with contextlib.closing(sqlite3.connect(DB_PATH)) as conn, conn:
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
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 1  # the free host has a fraction of one CPU, extra threads only burn it
            sess = ort.InferenceSession(str(ONNX_PATH), opts, providers=["CPUExecutionProvider"])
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
        if isinstance(p_ckpt, dict) and "threshold" in p_ckpt:
            thresh = float(p_ckpt["threshold"])
    return ("torch", model), classes, protos, thresh


init_db()
MODEL, CLASS_NAMES, PROTOTYPES, OOD_THRESH = load_classifier()


def get_gemini_client():
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        return None
    return _gemini_client(api_key)


@functools.lru_cache(maxsize=1)
def _gemini_client(api_key: str):
    """Reused so each scan does not pay for a new secure connection."""
    from google import genai
    return genai.Client(api_key=api_key)


def _detect_image_mime(image_bytes: bytes) -> str:
    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            if img.format and img.format in Image.MIME:
                return Image.MIME[img.format]
    except Exception:
        pass
    return "image/jpeg"


def run_model(inp: np.ndarray, cls: int | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Logits, embedding and the Grad-CAM map of class `cls` (the top answer by default)."""
    backend_kind, engine = MODEL
    if backend_kind == "onnx":
        logits, emb, cams = engine.run(["logits", "embedding", "cams"], {"image": inp})
        return logits[0], emb, cams[0, int(logits[0].argmax()) if cls is None else cls]
    import torch
    import torch.nn.functional as F
    with torch.no_grad():
        feats = engine.features(torch.from_numpy(inp))
        emb = F.normalize(engine.avgpool(feats).flatten(1), dim=1).numpy()
    feats.requires_grad_()
    logits = engine.classifier(engine.avgpool(feats).flatten(1))[0]
    grad, = torch.autograd.grad(logits.max() if cls is None else logits[cls], feats)
    cam = torch.relu((grad.mean((2, 3), keepdim=True) * feats).sum(1))[0].detach().numpy()
    return logits.detach().numpy(), emb, cam


def predict_local(image_bytes: bytes, lang: str = "th") -> dict[str, Any]:
    if MODEL is None:
        raise HTTPException(status_code=503, detail="Model weights not found")
    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            rgb = ImageOps.exif_transpose(img).convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        msg = (
            "Uploaded file is not a supported image"
            if (lang or "").strip().lower() == "en"
            else "ไฟล์ที่อัปโหลดไม่ใช่รูปภาพที่รองรับ"
        )
        raise HTTPException(status_code=400, detail=msg) from exc

    logits, emb, cam = run_model(preprocess_rgb(rgb))
    probs = softmax_np(logits)
    ood_sim = float((emb @ PROTOTYPES.T).max()) if PROTOTYPES is not None else 1.0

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
        "heatmap_input": (rgb, cam),
        "photo_issue": photo_issue(rgb),
    }


def make_heatmap(local_res: dict[str, Any]) -> bytes | None:
    """Takes a second look at double resolution. A healthy result has no damage to point at, so it gets none."""
    if DISEASES[local_res["disease_id"]]["part"] == "healthy":
        return None
    rgb, cam = local_res["heatmap_input"]
    fine = run_model(preprocess_rgb(rgb, 448), CLASS_NAMES.index(local_res["disease_id"]))[2]
    return render_heatmap(rgb, cam, fine)


async def check_plant_and_draw(local_res: dict[str, Any], image_bytes: bytes) -> tuple[bool, bytes | None]:
    """Is it clearly another plant, and the heatmap. Drawn while waiting for Gemini, so the farmer waits once."""
    answer, heatmap = await asyncio.gather(
        run_in_threadpool(gemini_plant_check, image_bytes), run_in_threadpool(make_heatmap, local_res)
    )
    return answer == "no", heatmap


# How often answers were right in cross-validation, measured in ml/results/README.md (1 Jan 2027).
# These two answers were right only about 1 time in 4 below a score of 99.
WEAK_BELOW_99 = {"Healthy_Fruit", "Leaf spot on fruit"}
LINE_LEVELS = {
    "high": "🔍 AI มั่นใจ (ตอนทดสอบกับภาพน้อยหน่า คำตอบระดับนี้ถูกราว 9 ใน 10 ภาพ)",
    "mid": "🔍 AI ค่อนข้างมั่นใจ (ตอนทดสอบกับภาพน้อยหน่า คำตอบระดับนี้ถูกราว 7 ใน 10 ภาพ) เทียบกับอาการด้านล่างก่อนนะครับ",
    "low": "⚠️ ควรถ่ายซ้ำ (ตอนทดสอบกับภาพน้อยหน่า คำตอบระดับนี้ถูกไม่ถึงครึ่ง) ถ่ายใหม่ให้ใกล้และชัดขึ้นก่อนตัดสินใจนะครับ",
}


def confidence_level(disease_id: str, conf: float) -> str:
    if conf < 65:
        return "unsure"
    if conf < 90 or (conf <= 99 and disease_id in WEAK_BELOW_99):
        return "low"
    if conf <= 99 or disease_id == "Leaf spot on fruit":
        return "mid"
    return "high"


def gemini_verify_image(image_bytes: bytes, lang: str = "th") -> dict[str, Any] | None:
    client = get_gemini_client()
    if client is None:
        return None
    is_en = (lang or "").strip().lower() == "en"
    try:
        from google.genai import types
        valid_keys = list(DISEASES.keys())
        mime_type = _detect_image_mime(image_bytes)
        if is_en:
            prompt = (
                "You are a custard apple (sugar apple) plant pathology expert.\n"
                f'Inspect this image and reply with JSON only: {{"is_custard_apple": true/false, "disease_id": one of {valid_keys} or "Unknown", "note_en": "Short 1-sentence explanation in simple English for the farmer"}}'
            )
        else:
            prompt = (
                "คุณคือผู้เชี่ยวชาญโรคน้อยหน่า (Custard Apple / Sugar Apple)\n"
                f"ดูภาพนี้แล้วตอบเป็น JSON เท่านั้น: {{\"is_custard_apple\": true/false, \"disease_id\": หนึ่งใน {valid_keys} หรือ \"Unknown\", \"note_th\": \"คำอธิบายสั้นๆ 1 ประโยคสำหรับเกษตรกร\"}}"
            )
        resp = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=[
                types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
                prompt,
            ],
            config=types.GenerateContentConfig(response_mime_type="application/json"),
        )
        data = json.loads(resp.text)
        if isinstance(data, list) and data:
            data = data[0]
        if not isinstance(data, dict):
            return None
        for key in ("note_th", "note_en"):
            if DOSE_RE.search(str(data.get(key) or "")):
                data[key] = None
        return data
    except Exception as exc:
        print(f"GEMINI_VISION_ERROR: {exc}", flush=True)
        return None


OTHER_PLANT_NOTE = {
    "th": "ภาพนี้ดูเหมือนจะเป็นพืชหรือสิ่งอื่น ไม่ใช่น้อยหน่าครับ ถ้าเป็นน้อยหน่าจริง ลองถ่ายใบหรือผลให้ใกล้และชัดขึ้นอีกครั้งนะครับ",
    "en": "This photo seems to show something other than custard apple. If it really is custard apple, please retake the leaf or fruit closer and sharper.",
}
PLANT_CHECK_PROMPT = (
    "What does this photo mainly show? Reply with JSON only: "
    '{"subject": "short name", "custard_apple": "yes" or "no" or "unsure"}\n'
    'Say "yes" for custard apple / sugar apple (Annona squamosa), atemoya and their hybrids: leaf, fruit, branch or whole tree, '
    "including diseased, rotten, blackened or insect-covered parts.\n"
    'Say "no" only if you can clearly see that it is something else, such as another plant species, soil, an object, a person or a place. '
    "Soursop (Annona muricata, fruit with soft spines) is a different plant, so it is a \"no\".\n"
    'Say "unsure" if it could be custard apple but the photo is too close, blurry or damaged to tell.'
)


def gemini_plant_check(image_bytes: bytes) -> str | None:
    """"yes", "no", "unsure", or None when Gemini cannot answer. Only "no" may turn a photo away."""
    client = get_gemini_client()
    if client is None:
        return None
    try:
        from google.genai import types
        # A small re-encoded copy is faster to send and carries no EXIF location
        with Image.open(io.BytesIO(image_bytes)) as img:
            small = ImageOps.exif_transpose(img).convert("RGB")
        small.thumbnail((768, 768))
        buf = io.BytesIO()
        small.save(buf, "JPEG", quality=85)
        resp = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=[types.Part.from_bytes(data=buf.getvalue(), mime_type="image/jpeg"), PLANT_CHECK_PROMPT],
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                http_options=types.HttpOptions(timeout=10_000),  # milliseconds; every scan waits for this call
            ),
        )
        data = json.loads(resp.text)
        if isinstance(data, list) and data:
            data = data[0]
        answer = str(data.get("custard_apple")).strip().lower()
        return answer if answer in ("yes", "no", "unsure") else None
    except Exception as exc:
        print(f"GEMINI_PLANT_CHECK_ERROR: {exc}", flush=True)
        return None


LABEL_ADVICE_TH = "เรื่องอัตราผสมและจำนวนวันหยุดพ่นก่อนเก็บ ให้ทำตามฉลากที่ขึ้นทะเบียนของยาที่ใช้ หรือถามเจ้าหน้าที่เกษตรใกล้บ้านครับ ตอนนี้ NaCare ยังไม่แสดงตัวเลขจนกว่าจะตรวจยืนยันแล้ว"
LABEL_ADVICE_EN = "For mixing rates and days to wait before harvest, follow the registered label of your product or ask a local agriculture officer. NaCare is not showing these numbers until they are verified."
DOSE_QUESTION_RE = re.compile(r"ลิตร|ผสม|อัตรา|เท่าไ|กี่|เก็บ|\d+ ?l\b|lit(er|re)|\bmix|\brate|dose|dosage|how much|how many|harvest|\bpick", re.I)
# shortcut: only catches a number followed by a unit (or "N days" near spraying/harvest), remove once doses are verified
_NUM = r"(?:\d[\d.,]*|ครึ่ง|หนึ่ง|สอง|สาม|สี่|ห้า|\b(?:half|one|two|three|four|five))\s*(?:-|–|ถึง|to|a|an)?\s*(?:\d[\d.,]*)?\s*"
DOSE_RE = re.compile(
    _NUM + r"(?:มล|มิลลิลิตร|ซีซี|กรัม|กก|กิโลกรัม|ช้อน|ลิตร|ฝา|(?:ml|cc|g|kg|l|grams?|milli\w+|lit(?:er|re)s?|tbsp|tsp|tablespoons?|teaspoons?|spoons?|caps?)\b)"
    + r"|(?:พ่น|เก็บ|spray|harvest)[^\n]{0,80}?" + _NUM + r"(?:วัน|สัปดาห์|อาทิตย์|days?\b|weeks?\b)"
    + r"|" + _NUM + r"(?:วัน|สัปดาห์|อาทิตย์|days?\b|weeks?\b)[^\n]{0,80}?(?:พ่น|เก็บ|spray|harvest)",
    re.I,
)


def answer_farmer_question(question: str, disease_id: str | None = None, lang: str = "th") -> str:
    d = DISEASES.get(disease_id) if disease_id else None
    is_en = (lang or "").strip().lower() == "en"
    advice = LABEL_ADVICE_EN if is_en else LABEL_ADVICE_TH
    client = get_gemini_client()
    if client is not None:
        try:
            if is_en:
                name_en = d.get("name_en") or d["id"] if d else ""
                drug_en = (d.get("drug_name_en") or d.get("drug_name", "")) if d else ""
                symptoms_en = (d.get("symptoms_en") or d.get("symptoms", "")) if d else ""
                ctx = f"Context: The farmer recently detected '{name_en}' (recommended product: {drug_en}, symptoms: {symptoms_en})\n" if d else ""
                prompt = (
                    "You are 'Nong Na', NACARE's custard apple orchard care assistant. "
                    "Reply warmly, politely, and concisely (2-5 lines) in simple, easy-to-read English. "
                    "Address the user naturally as 'you'. Never give a mixing rate, amount, or number of days to wait before harvest; say to follow the registered product label or ask an agriculture officer.\n"
                    f"{ctx}Farmer's question: {question}"
                )
            else:
                ctx = f"บริบท: เกษตรกรเพิ่งตรวจพบ '{d['th']}' (ยาแนะนำ: {d['drug_name']}, อาการ: {d['symptoms']})\n" if d else ""
                prompt = (
                    "คุณคือ 'น้องหน่า' ผู้ช่วยดูแลสวนน้อยหน่าของ NACARE พูดคุยสุภาพ เป็นกันเอง อบอุ่น อ่านเข้าใจง่าย ตอบกระชับ 2-5 บรรทัด ไม่แข็งทื่อ\n"
                    "ข้อกำหนดการเรียกผู้ใช้: ห้ามเรียกผู้ใช้ว่า คุณลุง คุณป้า คุณพ่อ คุณแม่ หรือคุณพี่ โดยเด็ดขาด ให้ใช้คำว่า 'คุณ' หรือใช้ภาษาไทยที่สุภาพเป็นกลางโดยไม่เดาอายุผู้ใช้\n"
                    "ห้ามบอกอัตราผสม ปริมาณยา หรือจำนวนวันหยุดพ่นก่อนเก็บเกี่ยวเด็ดขาด ให้บอกว่าทำตามฉลากที่ขึ้นทะเบียนหรือถามเจ้าหน้าที่เกษตร\n"
                    f"{ctx}ข้อความจากเกษตรกร: {question}"
                )
            resp = client.models.generate_content(model="gemini-3.5-flash-lite", contents=prompt)
            if resp.text:
                text = resp.text.strip()
                return advice if DOSE_RE.search(text) else text
        except Exception as exc:
            print(f"GEMINI_CHAT_ERROR: {exc}", flush=True)

    if is_en:
        q_lower = question.lower()
        if d:
            name_en = d.get("name_en") or d["id"]
            prevention_en = d.get("prevention_en") or d.get("prevention", "")
            treatment_en = d.get("treatment_en") or d.get("treatment", "")
            sprayed = d.get("part") != "healthy"
            if sprayed and DOSE_QUESTION_RE.search(question):
                return advice
            if "rain" in q_lower or "wet" in q_lower or "ฝน" in question:
                return f"For {name_en}: during frequent rain, add a spreader-sticker so the spray adheres well, and spray in the morning when there are at least 3-4 sunny hours before rain."
            if "harvest" in q_lower or "pick" in q_lower or "เก็บ" in question:
                return f"For {name_en}: no chemical spray is needed, so you can harvest normally."
            if "prevent" in q_lower or "ป้องกัน" in question:
                return f"To help prevent {name_en}: {prevention_en}"
            if sprayed:
                return f"For {name_en}: {treatment_en} {advice}"
            return f"For {name_en}: {treatment_en}"
        return "You can upload a photo of your custard apple leaf or fruit for screening, or ask me about any disease and orchard care."

    if d:
        sprayed = d.get("part") != "healthy"
        if sprayed and DOSE_QUESTION_RE.search(question):
            return advice
        if "ฝน" in question:
            return f"สำหรับ {d['short_th']}: หากฝนตกบ่อยควรผสมสารจับใบช่วยให้ยาเกาะผิว และเลือกพ่นช่วงเช้าที่แดดออกอย่างน้อย 3-4 ชั่วโมงก่อนฝนตกครับ"
        if "เก็บ" in question or "ใกล้เก็บ" in question:
            return f"สำหรับ {d['short_th']}: ไม่จำเป็นต้องพ่นสารเคมี สามารถเก็บเกี่ยวได้ตามปกติครับ"
        if "ป้องกัน" in question:
            return f"วิธีป้องกัน {d['short_th']}: {d['prevention']}"
        return f"สำหรับ {d['short_th']}: {d['treatment']}" + (f" {advice}" if sprayed else "")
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
async def predict_endpoint(file: UploadFile = File(...), lang: str = Form("th")):
    lang_norm = "en" if (lang or "").strip().lower() == "en" else "th"
    image_bytes = await file.read()
    local_res = await run_in_threadpool(predict_local, image_bytes, lang_norm)
    disease_id = local_res["disease_id"]
    source = "local_model"
    note = None
    heatmap = None
    other_plant = False
    confident = local_res["is_custard_apple"] and not local_res["low_confidence"]
    if confident:
        other_plant, heatmap = await check_plant_and_draw(local_res, image_bytes)

    if not confident:
        g_res = await run_in_threadpool(gemini_verify_image, image_bytes, lang_norm)
        if g_res and not g_res.get("is_custard_apple", True):
            fallback_note = (
                "This photo does not appear to be a custard apple leaf or fruit. Please take a clearer photo and try again."
                if lang_norm == "en"
                else "ภาพนี้ดูเหมือนจะไม่ใช่ใบหรือผลน้อยหน่าครับ รบกวนถ่ายภาพใบหรือผลน้อยหน่าส่งมาใหม่อีกครั้งนะครับ"
            )
            g_note = (g_res.get("note_en") or g_res.get("note_th")) if lang_norm == "en" else (g_res.get("note_th") or g_res.get("note_en"))
            return {
                "is_custard_apple": False,
                "disease_id": None,
                "confidence_pct": local_res["confidence_pct"],
                "low_confidence": True,
                "source": "gemini_fallback",
                "note": g_note or fallback_note,
                "photo_issue": local_res["photo_issue"],
                "disease": None,
                "top_predictions": local_res["top_predictions"],
            }

        g_id = g_res.get("disease_id") if g_res else None
        if g_res and g_id in DISEASES:
            disease_id = g_id
            source = "gemini_fallback"
            note = (g_res.get("note_en") or g_res.get("note_th")) if lang_norm == "en" else (g_res.get("note_th") or g_res.get("note_en"))
        elif not local_res["is_custard_apple"]:
            ood_note = (
                "This photo does not appear to be a custard apple leaf or fruit. Please take a clearer photo and try again."
                if lang_norm == "en"
                else "ภาพนี้ดูเหมือนจะไม่ใช่ใบหรือผลน้อยหน่าครับ รบกวนถ่ายภาพใบหรือผลน้อยหน่าให้เห็นชัดๆ แล้วส่งมาใหม่อีกครั้งนะครับ"
            )
            return {
                "is_custard_apple": False,
                "disease_id": None,
                "confidence_pct": local_res["confidence_pct"],
                "low_confidence": True,
                "source": "ood_gate",
                "note": ood_note,
                "photo_issue": local_res["photo_issue"],
                "disease": None,
                "top_predictions": local_res["top_predictions"],
            }
    # The local model can be sure about other plants too. Gemini may only turn the photo away here, never change the answer
    elif other_plant:
        return {
            "is_custard_apple": False,
            "disease_id": None,
            "confidence_pct": local_res["confidence_pct"],
            "low_confidence": local_res["low_confidence"],
            "source": "gemini_plant_check",
            "note": OTHER_PLANT_NOTE[lang_norm],
            "photo_issue": local_res["photo_issue"],
            "disease": None,
            "top_predictions": local_res["top_predictions"],
        }

    # The heatmap and confidence belong to the local model's answer, so drop both when Gemini picked another disease
    same_answer = disease_id == local_res["disease_id"]
    if not confident and same_answer:
        heatmap = await run_in_threadpool(make_heatmap, local_res)
    return {
        "is_custard_apple": True,
        "disease_id": disease_id,
        "confidence_pct": local_res["confidence_pct"] if same_answer else None,
        "low_confidence": local_res["low_confidence"],
        "confidence_level": "gemini" if source == "gemini_fallback" else confidence_level(disease_id, local_res["confidence_pct"]),
        "source": source,
        "note": note,
        "photo_issue": local_res["photo_issue"],
        "disease": DISEASES[disease_id],
        "top_predictions": local_res["top_predictions"],
        "heatmap": f"data:image/jpeg;base64,{base64.b64encode(heatmap).decode()}" if heatmap else None,
    }


@app.get("/api/heatmap/{key}.jpg")
def heatmap_image(key: str):
    if key not in LINE_HEATMAPS:
        raise HTTPException(status_code=404, detail="Heatmap expired")
    return Response(LINE_HEATMAPS[key], media_type="image/jpeg")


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
            try:
                with Image.open(io.BytesIO(raw)) as img:
                    img.verify()
            except (UnidentifiedImageError, OSError) as exc:
                raise HTTPException(status_code=400, detail="ไฟล์ที่อัปโหลดไม่ใช่รูปภาพที่รองรับ") from exc
            FEEDBACK_IMG_DIR.mkdir(parents=True, exist_ok=True)
            fname = f"{uuid.uuid4().hex}.jpg"
            dest = FEEDBACK_IMG_DIR / fname
            dest.write_bytes(raw)
            saved_path = str(dest.relative_to(BACKEND_DIR))

    with contextlib.closing(sqlite3.connect(DB_PATH)) as conn, conn:
        conn.execute(
            "INSERT INTO feedback (predicted_id, is_correct, suggested_id, image_path) VALUES (?, ?, ?, ?)",
            (predicted_id, int(is_correct), suggested_id, saved_path),
        )
    return {"status": "saved"}


def _set_line_session(user_id: str, disease_id: str) -> None:
    with contextlib.closing(sqlite3.connect(DB_PATH)) as conn, conn:
        conn.execute(
            """
            INSERT INTO line_sessions (user_id, last_disease_id, updated_at)
            VALUES (?, ?, CURRENT_TIMESTAMP)
            ON CONFLICT(user_id) DO UPDATE SET last_disease_id = excluded.last_disease_id, updated_at = CURRENT_TIMESTAMP
            """,
            (user_id, disease_id),
        )


def _get_line_session(user_id: str) -> str | None:
    with contextlib.closing(sqlite3.connect(DB_PATH)) as conn:
        row = conn.execute("SELECT last_disease_id FROM line_sessions WHERE user_id = ?", (user_id,)).fetchone()
        return row[0] if row else None


@app.post("/webhook/line")
async def line_webhook(request: Request):
    body = await request.body()
    secret = os.getenv("LINE_CHANNEL_SECRET", "").strip()
    token = os.getenv("LINE_CHANNEL_ACCESS_TOKEN", "").strip()
    signature = request.headers.get("x-line-signature", "")

    if not secret:
        raise HTTPException(status_code=503, detail="LINE webhook is not configured")
    if not verify_line_signature(body, signature, secret):
        raise HTTPException(status_code=400, detail="Invalid LINE signature")

    try:
        payload = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=400, detail="Invalid JSON payload") from exc

    proto = request.headers.get("x-forwarded-proto", "").split(",")[0].strip().lower()
    base_url = str(request.base_url).rstrip("/")
    if proto == "https" and base_url.startswith("http://"):
        base_url = "https://" + base_url[len("http://"):]

    for event in payload.get("events", []):
        try:
            reply_token = event.get("replyToken")
            if not reply_token:
                continue

            event_type = event.get("type")
            source = event.get("source", {})
            session_id = source.get("userId") or source.get("groupId") or source.get("roomId") or "anonymous"
            replies: list[dict[str, Any]] = []

            if event_type == "follow":
                replies.append(build_guide_flex())
            elif event_type == "message":
                msg = event.get("message", {})
                msg_type = msg.get("type")

                if msg_type == "image" and token:
                    img_bytes = await fetch_line_image(msg["id"], token)
                    local_res = await run_in_threadpool(predict_local, img_bytes, "th")
                    d_id = local_res["disease_id"]
                    status = LINE_LEVELS.get(confidence_level(d_id, local_res["confidence_pct"]))
                    note = None
                    heatmap = None
                    other_plant = False
                    confident = local_res["is_custard_apple"] and not local_res["low_confidence"]
                    if confident:
                        other_plant, heatmap = await check_plant_and_draw(local_res, img_bytes)
                    if not confident:
                        g_res = await run_in_threadpool(gemini_verify_image, img_bytes, "th")
                        if g_res and not g_res.get("is_custard_apple", True):
                            replies.append({
                                "type": "text",
                                "text": "ภาพนี้ดูเหมือนจะไม่ใช่ใบหรือผลน้อยหน่าครับ รบกวนถ่ายภาพใบหรือผลน้อยหน่าให้เห็นชัดๆ แล้วส่งมาใหม่อีกครั้งนะครับ",
                                "quickReply": default_quick_reply(),
                            })
                        elif g_res and g_res.get("disease_id") in DISEASES:
                            d_id = g_res["disease_id"]
                            if d_id == local_res["disease_id"]:
                                status = "🔍 ตรวจซ้ำด้วย Gemini แล้ว เทียบกับอาการด้านล่างก่อนนะครับ"
                            else:
                                status = "🔍 ผลจากการตรวจซ้ำด้วย Gemini เทียบกับอาการด้านล่างก่อนนะครับ"
                            note = g_res.get("note_th")
                        elif not local_res["is_custard_apple"]:
                            replies.append({
                                "type": "text",
                                "text": "ภาพนี้ดูเหมือนจะไม่ใช่ใบหรือผลน้อยหน่าครับ รบกวนถ่ายภาพใบหรือผลน้อยหน่าให้เห็นชัดๆ แล้วส่งมาใหม่อีกครั้งนะครับ",
                                "quickReply": default_quick_reply(),
                            })
                        else:
                            guesses = ", ".join(
                                DISEASES[p["disease_id"]]["short_th"] for p in local_res["top_predictions"]
                            )
                            status = f"⚠️ AI ไม่แน่ใจ อาจเป็น: {guesses}"
                            note = "ลองถ่ายใหม่ให้ใกล้และชัดขึ้น เห็นรอยผิดปกติเต็มภาพนะครับ"
                    elif other_plant:
                        replies.append({"type": "text", "text": OTHER_PLANT_NOTE["th"], "quickReply": default_quick_reply()})

                    photo_warning = PHOTO_WARNINGS.get(local_res["photo_issue"])
                    if replies and photo_warning:
                        replies[0]["text"] = photo_warning
                    if not replies:
                        _set_line_session(session_id, d_id)
                        note = "\n".join(filter(None, [photo_warning, note, SIMILAR_FRUIT_HINT if d_id in SIMILAR_FRUIT else None])) or None
                        heatmap_url = None
                        if not confident and d_id == local_res["disease_id"]:
                            heatmap = await run_in_threadpool(make_heatmap, local_res)
                        if heatmap and base_url.startswith("https://"):
                            heatmap_url = f"{base_url}/api/heatmap/{store_line_heatmap(heatmap)}.jpg"
                        replies.append(build_diagnosis_flex(DISEASES[d_id], status, note, heatmap_url))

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
                            _set_line_session(session_id, target)
                            replies.append(build_diagnosis_flex(DISEASES[target]))
                    if not replies:
                        matched_id = next((k for k in DISEASES if k in text), None) or _get_line_session(session_id)
                        ans = await run_in_threadpool(answer_farmer_question, text, matched_id, "th")
                        replies.append({"type": "text", "text": ans, "quickReply": default_quick_reply()})
                else:
                    replies.append({
                        "type": "text",
                        "text": "ขออภัยครับ ตอนนี้ระบบรองรับเฉพาะข้อความและรูปภาพใบ/ผลน้อยหน่าครับ กดปุ่มด้านล่างเพื่อส่งรูปได้เลยครับ",
                        "quickReply": default_quick_reply(),
                    })

            if replies and token:
                await reply_line_messages(reply_token, replies, token)
        except Exception as exc:
            print(f"LINE_EVENT_ERROR: {exc}", flush=True)

    return {"status": "ok"}


class RevalidatedStatic(StaticFiles):
    """ไม่มี Cache-Control เบราว์เซอร์จะเก็บหน้าเก่าไว้เองเป็นวัน (เคยทำให้อัตราผสมยาที่เอาออกแล้วยังโชว์)"""
    def file_response(self, *args, **kwargs):
        res = super().file_response(*args, **kwargs)
        res.headers["Cache-Control"] = "no-cache"
        return res


if (ROOT / "web").exists():
    app.mount("/web", RevalidatedStatic(directory=ROOT / "web", html=True), name="web")
if (ROOT / "Dataset_Clean").exists():
    app.mount("/Dataset_Clean", StaticFiles(directory=ROOT / "Dataset_Clean"), name="dataset")
