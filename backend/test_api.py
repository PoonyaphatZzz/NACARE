"""Automated tests for NACARE backend API and LINE Flex builders."""

import sys
from pathlib import Path

from fastapi.testclient import TestClient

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
