"""Automated tests for NACARE backend API and LINE Flex builders."""

import base64
import hashlib
import hmac
import io
import json
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

BACKEND_DIR = Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import main  # noqa: E402
from line_bot import (  # noqa: E402
    build_diagnosis_flex,
    build_diseases_carousel,
    build_guide_flex,
    build_seasons_carousel,
    verify_line_signature,
)

client = TestClient(main.app)


@pytest.fixture(autouse=True)
def isolated_db(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "DB_PATH", tmp_path / "test_nacare.db")
    monkeypatch.setattr(main, "FEEDBACK_IMG_DIR", tmp_path / "feedback_images")
    main.init_db()


def test_health():
    res = client.get("/api/health")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "ok"
    assert data["model_loaded"] is True
    assert len(data["classes"]) == 8


def test_diseases_and_seasons():
    res = client.get("/api/diseases")
    assert res.status_code == 200
    data = res.json()
    assert "Anthracnose" in data["diseases"]
    assert "Healthy_Fruit" in data["diseases"]
    assert len(data["seasons"]) == 3


def test_predict_real_image():
    img_path = Path(__file__).resolve().parent.parent / "Dataset_Clean" / "Mealy Bug" / "MealyBug1.jpg"
    with img_path.open("rb") as f:
        res = client.post("/api/predict", files={"file": ("MealyBug1.jpg", f, "image/jpeg")})
    assert res.status_code == 200
    data = res.json()
    assert data["is_custard_apple"] is True
    assert data["disease_id"] == "Mealy Bug"
    assert data["confidence_pct"] > 90.0


def test_predict_rejects_invalid_file():
    res = client.post("/api/predict", files={"file": ("bad.txt", b"not an image", "text/plain")})
    assert res.status_code == 400


def test_predict_rejects_non_custard_image():
    import io
    from PIL import Image
    buf = io.BytesIO()
    Image.new("RGB", (224, 224), (200, 200, 200)).save(buf, format="JPEG")
    res = client.post("/api/predict", files={"file": ("blank.jpg", buf.getvalue(), "image/jpeg")})
    assert res.status_code == 200
    data = res.json()
    assert data["is_custard_apple"] is False
    assert data["disease_id"] is None


def test_predict_rejects_non_custard_image_en(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "")
    buf = io.BytesIO()
    Image.new("RGB", (224, 224), (200, 200, 200)).save(buf, format="JPEG")
    res = client.post(
        "/api/predict",
        files={"file": ("blank.jpg", buf.getvalue(), "image/jpeg")},
        data={"lang": "en"},
    )
    assert res.status_code == 200
    data = res.json()
    assert data["is_custard_apple"] is False
    assert data["disease_id"] is None
    assert "custard apple" in data["note"].lower()

    res_bad = client.post(
        "/api/predict",
        files={"file": ("bad.txt", b"not an image", "text/plain")},
        data={"lang": "en"},
    )
    assert res_bad.status_code == 400
    assert "supported image" in res_bad.json()["detail"].lower()


def test_predict_ood_gemini_unknown_does_not_leak(monkeypatch):
    monkeypatch.setattr(
        main,
        "gemini_verify_image",
        lambda _bytes, _lang="th": {"is_custard_apple": True, "disease_id": "Unknown", "note_en": "Unclear"},
    )
    buf = io.BytesIO()
    Image.new("RGB", (224, 224), (200, 200, 200)).save(buf, format="JPEG")
    res = client.post(
        "/api/predict",
        files={"file": ("blank.jpg", buf.getvalue(), "image/jpeg")},
        data={"lang": "en"},
    )
    assert res.status_code == 200
    data = res.json()
    assert data["is_custard_apple"] is False
    assert data["disease_id"] is None
    assert data["source"] == "ood_gate"


def test_chat_fallback(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "")
    res = client.post("/api/chat", json={"question": "ถัง 200 ลิตรใช้เท่าไหร่", "disease_id": "Anthracnose"})
    assert res.status_code == 200
    assert "300" in res.json()["answer"]


def test_chat_fallback_english(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "")
    res = client.post(
        "/api/chat",
        json={"question": "How much for a 200L tank?", "disease_id": "Anthracnose", "lang": "en"},
    )
    assert res.status_code == 200
    ans = res.json()["answer"]
    assert "300 g" in ans
    assert "Anthracnose" in ans

    res_generic = client.post(
        "/api/chat",
        json={"question": "How can I care for my orchard?", "lang": "en"},
    )
    assert res_generic.status_code == 200
    assert "custard apple" in res_generic.json()["answer"].lower()


def test_chat_healthy_harvest_guard(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "")
    res_en = client.post(
        "/api/chat",
        json={"question": "Can I harvest soon?", "disease_id": "Healthy_Fruit", "lang": "en"},
    )
    assert res_en.status_code == 200
    ans_en = res_en.json()["answer"]
    assert "harvest normally" in ans_en.lower()
    assert "at least -" not in ans_en

    res_th = client.post(
        "/api/chat",
        json={"question": "ใกล้เก็บแล้วทำยังไงดี", "disease_id": "Healthy_Fruit", "lang": "th"},
    )
    assert res_th.status_code == 200
    ans_th = res_th.json()["answer"]
    assert "เก็บเกี่ยวได้ตามปกติ" in ans_th
    assert "อย่างน้อย -" not in ans_th


def test_line_webhook_signature_and_follow(monkeypatch):
    payload = json.dumps({
        "events": [{"type": "follow", "replyToken": "tok-123", "source": {"userId": "u1"}}]
    }).encode("utf-8")

    monkeypatch.setenv("LINE_CHANNEL_SECRET", "")
    res_unconf = client.post("/webhook/line", content=payload)
    assert res_unconf.status_code == 503

    secret = "test-line-secret"
    monkeypatch.setenv("LINE_CHANNEL_SECRET", secret)
    monkeypatch.setenv("LINE_CHANNEL_ACCESS_TOKEN", "test-token")

    res_bad = client.post("/webhook/line", content=payload, headers={"x-line-signature": "bad"})
    assert res_bad.status_code == 400

    sent: list[tuple[str, list[dict]]] = []

    async def fake_reply(reply_token, messages, access_token):
        sent.append((reply_token, messages))

    monkeypatch.setattr(main, "reply_line_messages", fake_reply)
    sig = base64.b64encode(hmac.new(secret.encode("utf-8"), payload, hashlib.sha256).digest()).decode("utf-8")
    res_ok = client.post("/webhook/line", content=payload, headers={"x-line-signature": sig})
    assert res_ok.status_code == 200
    assert res_ok.json()["status"] == "ok"
    assert len(sent) == 1
    assert sent[0][0] == "tok-123"
    assert sent[0][1][0]["type"] == "flex"


def test_feedback():
    res = client.post(
        "/api/feedback",
        data={"predicted_id": "Mealy Bug", "is_correct": "true"},
    )
    assert res.status_code == 200
    assert res.json()["status"] == "saved"


def test_line_builders_and_signature():
    guide = build_guide_flex()
    assert guide["type"] == "flex"
    diag = build_diagnosis_flex(main.DISEASES["Anthracnose"], 95.5)
    assert "แมนโคเซบ" in str(diag)
    for item in diag["quickReply"]["items"]:
        assert len(item["action"]["label"]) <= 20
    diseases_car = build_diseases_carousel(main.DISEASES)
    assert len(diseases_car["contents"]["contents"]) == 6
    seasons_car = build_seasons_carousel(main.SEASONS, main.DISEASES)
    assert len(seasons_car["contents"]["contents"]) == 3
    assert verify_line_signature(b"{}", "bad-sig", "secret") is False
