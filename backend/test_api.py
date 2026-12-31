"""Automated tests for NACARE backend API and LINE Flex builders."""

import base64
import hashlib
import hmac
import io
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageFilter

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
    monkeypatch.setenv("GEMINI_API_KEY", "")  # tests must never spend the real quota
    main.init_db()


def test_health():
    res = client.get("/api/health")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "ok"
    assert data["model_loaded"] is True
    assert len(data["classes"]) == 8


def test_web_page_is_revalidated():
    for path in ("/web/", "/web/index.html", "/web/sw.js"):
        res = client.get(path)
        assert res.headers["cache-control"] == "no-cache"
    again = client.get("/web/", headers={"If-None-Match": client.get("/web/").headers["etag"]})
    assert again.status_code == 304 and again.headers["cache-control"] == "no-cache"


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
    assert res.json()["answer"] == main.LABEL_ADVICE_TH


def test_chat_fallback_english(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "")
    res = client.post(
        "/api/chat",
        json={"question": "How much for a 200L tank?", "disease_id": "Anthracnose", "lang": "en"},
    )
    assert res.status_code == 200
    assert res.json()["answer"] == main.LABEL_ADVICE_EN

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
    diag = build_diagnosis_flex(main.DISEASES["Anthracnose"])
    assert "%" not in diag["altText"] and "ความมั่นใจ" not in str(diag)
    assert "แมนโคเซบ" in str(diag)
    for item in diag["quickReply"]["items"]:
        assert len(item["action"]["label"]) <= 20
    diseases_car = build_diseases_carousel(main.DISEASES)
    assert len(diseases_car["contents"]["contents"]) == 6
    seasons_car = build_seasons_carousel(main.SEASONS, main.DISEASES)
    assert len(seasons_car["contents"]["contents"]) == 3
    assert verify_line_signature(b"{}", "bad-sig", "secret") is False


MEALY = Path(__file__).resolve().parent.parent / "Dataset_Clean" / "Mealy Bug" / "MealyBug1.jpg"


def test_predict_returns_heatmap():
    data = client.post("/api/predict", files={"file": ("m.jpg", MEALY.read_bytes(), "image/jpeg")}).json()
    color, raw = (base64.b64decode(data[k].removeprefix("data:image/jpeg;base64,")) for k in ("heatmap", "heatmap_dim"))
    with Image.open(io.BytesIO(color)) as heat, Image.open(MEALY) as photo:
        r, _, b = (np.asarray(heat, dtype=float) - np.asarray(photo.convert("RGB").resize(heat.size), dtype=float)).transpose(2, 0, 1)
        assert (r - b).max() > 60  # red laid over the photo is the default style
    with Image.open(io.BytesIO(raw)) as heat, Image.open(MEALY) as photo:
        assert heat.format == "JPEG" and max(heat.size) <= 640
        assert abs(heat.width / heat.height - photo.width / photo.height) < 0.02
        before = np.asarray(photo.convert("L").resize(heat.size), dtype=float)
        after = np.asarray(heat.convert("L"), dtype=float)
        kept = np.abs(after - before) < 12  # influential area stays as it was, the rest is dimmed
        assert 0.02 < kept.mean() < 0.6 and after[~kept].mean() < before[~kept].mean() * 0.7


def test_healthy_result_has_no_heatmap():
    healthy = BACKEND_DIR.parent / "web" / "healthy-fruit.jpg"
    data = client.post("/api/predict", files={"file": ("h.jpg", healthy.read_bytes(), "image/jpeg")}).json()
    assert data["disease_id"] == "Healthy_Fruit" and data["heatmap"] is None and data["heatmap_dim"] is None


@pytest.mark.parametrize("gemini_id, has_heatmap", [("Mealy Bug", True), ("Anthracnose", False)])
def test_heatmap_dropped_when_gemini_disagrees(monkeypatch, gemini_id, has_heatmap):
    real = main.predict_local
    monkeypatch.setattr(main, "predict_local", lambda b, lang="th": {**real(b, lang), "low_confidence": True})
    monkeypatch.setattr(main, "gemini_verify_image", lambda _b, _l="th": {"is_custard_apple": True, "disease_id": gemini_id})
    data = client.post("/api/predict", files={"file": ("m.jpg", MEALY.read_bytes(), "image/jpeg")}).json()
    assert data["disease_id"] == gemini_id
    assert bool(data["heatmap"]) is has_heatmap
    assert (data["confidence_pct"] is not None) is has_heatmap
    assert data["confidence_level"] == "gemini"


@pytest.mark.parametrize("proto, has_heatmap", [("https", True), ("http", False)])
def test_line_image_reply_has_heatmap(monkeypatch, proto, has_heatmap):
    monkeypatch.setenv("LINE_CHANNEL_SECRET", "test-line-secret")
    monkeypatch.setenv("LINE_CHANNEL_ACCESS_TOKEN", "test-token")
    monkeypatch.setattr(main, "LINE_HEATMAPS", {})
    sent: list[dict] = []

    async def fake_fetch(_id, _token):
        return MEALY.read_bytes()

    async def fake_reply(_reply_token, messages, _access_token):
        sent.extend(messages)

    monkeypatch.setattr(main, "fetch_line_image", fake_fetch)
    monkeypatch.setattr(main, "reply_line_messages", fake_reply)
    payload = json.dumps({"events": [{"type": "message", "replyToken": "t", "source": {"userId": "u1"}, "message": {"type": "image", "id": "1"}}]}).encode()
    sig = base64.b64encode(hmac.new(b"test-line-secret", payload, hashlib.sha256).digest()).decode()
    client.post("/webhook/line", content=payload, headers={"x-line-signature": sig, "x-forwarded-proto": proto})
    images = [c for c in sent[0]["contents"]["body"]["contents"] if c["type"] == "image"]
    assert bool(images) is has_heatmap
    if has_heatmap:
        assert images[0]["url"].startswith("https://")
        links = [c["action"]["uri"] for c in sent[0]["contents"]["body"]["contents"] if c["type"] == "text" and "action" in c]
        assert len(links) == 1 and links[0] != images[0]["url"]
        res = client.get(images[0]["url"].removeprefix("https://testserver"))
        assert res.status_code == 200 and res.headers["content-type"] == "image/jpeg"


def test_line_heatmap_store_is_bounded(monkeypatch):
    monkeypatch.setattr(main, "LINE_HEATMAPS", {})
    first = main.store_line_heatmap(b"x")
    for _ in range(200):
        main.store_line_heatmap(b"y")
    assert len(main.LINE_HEATMAPS) == 200
    assert client.get(f"/api/heatmap/{first}.jpg").status_code == 404


def _line_reply(monkeypatch, message):
    monkeypatch.setenv("LINE_CHANNEL_SECRET", "test-line-secret")
    monkeypatch.setenv("LINE_CHANNEL_ACCESS_TOKEN", "test-token")
    sent: list[dict] = []

    async def fake_fetch(_id, _token):
        return MEALY.read_bytes()

    async def fake_reply(_reply_token, messages, _access_token):
        sent.extend(messages)

    monkeypatch.setattr(main, "fetch_line_image", fake_fetch)
    monkeypatch.setattr(main, "reply_line_messages", fake_reply)
    payload = json.dumps({"events": [{"type": "message", "replyToken": "t", "source": {"userId": "u1"}, "message": message}]}).encode()
    sig = base64.b64encode(hmac.new(b"test-line-secret", payload, hashlib.sha256).digest()).decode()
    client.post("/webhook/line", content=payload, headers={"x-line-signature": sig})
    return json.dumps(sent, ensure_ascii=False)


@pytest.mark.parametrize("answer, rejected", [("no", True), ("yes", False), ("unsure", False), (None, False)])
def test_plant_check_only_turns_away_a_clear_no(monkeypatch, answer, rejected):
    monkeypatch.setattr(main, "gemini_plant_check", lambda _b: answer)
    data = client.post("/api/predict", files={"file": ("m.jpg", MEALY.read_bytes(), "image/jpeg")}).json()
    assert data["is_custard_apple"] is not rejected
    assert data["disease_id"] == (None if rejected else "Mealy Bug")
    if not rejected:
        assert data["confidence_level"] == "high" and data["heatmap"] and data["source"] == "local_model"
    reply = _line_reply(monkeypatch, {"type": "image", "id": "1"})
    assert ("ไม่ใช่น้อยหน่า" in reply) is rejected and ("เพลี้ยแป้ง" in reply) is not rejected


@pytest.mark.parametrize("text, expected", [
    ('{"subject": "orange", "custard_apple": "no"}', "no"), ('[{"custard_apple": "Yes"}]', "yes"),
    ('{"custard_apple": null}', None), ('{"custard_apple": false}', None), ("not json", None), ("[]", None),
])
def test_plant_check_reads_reply_safely(monkeypatch, text, expected):
    class Fake:
        def __init__(self): self.models = self
        def generate_content(self, **_): return type("R", (), {"text": text})
    monkeypatch.setattr(main, "get_gemini_client", Fake)
    assert main.gemini_plant_check(MEALY.read_bytes()) == expected


def test_line_treatment_button_shows_no_confidence(monkeypatch):
    reply = _line_reply(monkeypatch, {"type": "text", "text": "วิธีรักษา Mealy Bug"})
    assert "เพลี้ยแป้ง" in reply and "ความมั่นใจ" not in reply and "100%" not in reply


@pytest.mark.parametrize("gemini_id, expected, unexpected", [
    ("Mealy Bug", "ตรวจซ้ำด้วย Gemini แล้ว", "AI ไม่แน่ใจ"),
    ("Anthracnose", "ผลจากการตรวจซ้ำด้วย Gemini", "ความมั่นใจ"),
    (None, "AI ไม่แน่ใจ", "Gemini"),
])
def test_line_status_when_model_is_unsure(monkeypatch, gemini_id, expected, unexpected):
    real = main.predict_local
    monkeypatch.setattr(main, "predict_local", lambda b, lang="th": {**real(b, lang), "low_confidence": True})
    monkeypatch.setattr(main, "gemini_verify_image", lambda _b, _l="th": gemini_id and {"is_custard_apple": True, "disease_id": gemini_id})
    reply = _line_reply(monkeypatch, {"type": "image", "id": "1"})
    assert expected in reply and unexpected not in reply


@pytest.mark.parametrize("conf, expected", [(99.99, "AI มั่นใจ"), (93.0, "ค่อนข้างมั่นใจ"), (87.26, "ควรถ่ายซ้ำ")])
def test_line_shows_advice_instead_of_percent(monkeypatch, conf, expected):
    real = main.predict_local
    monkeypatch.setattr(main, "predict_local", lambda b, lang="th": {**real(b, lang), "confidence_pct": conf})
    reply = _line_reply(monkeypatch, {"type": "image", "id": "1"})
    assert expected in reply and f"{conf:.0f}" not in reply and "ความมั่นใจ" not in reply


@pytest.mark.parametrize("disease, conf, level", [
    ("Mealy Bug", 64.99, "unsure"), ("Mealy Bug", 65, "low"), ("Mealy Bug", 90, "mid"), ("Mealy Bug", 99, "mid"), ("Mealy Bug", 99.01, "high"),
    ("Healthy_Fruit", 98, "low"), ("Healthy_Fruit", 99.5, "high"),
    ("Leaf spot on fruit", 98, "low"), ("Leaf spot on fruit", 99.9, "mid"),
])
def test_confidence_level(disease, conf, level):
    assert disease in main.DISEASES and main.confidence_level(disease, conf) == level


@pytest.mark.parametrize("text, blocked", [
    ("ผสม 30 กรัม ต่อน้ำ 20 ลิตร", True),
    ("ใช้ ๓๐ กรัม", True),
    ("ใส่สองช้อนแกง", True),
    ("หยุดพ่นก่อนเก็บอย่างน้อย 14 วัน", True),
    ("Mix 15-20 ml in the tank", True),
    ("Stop spraying 7 to 14 days before harvest", True),
    ("Wait two weeks after spraying", True),
    ("ตัดแต่งกิ่งให้โปร่ง แล้วทำตามฉลาก", False),
    ("พ่นช่วงเช้าที่แดดออก 3-4 ชั่วโมง", False),
    ("Prune one branch and follow the label", False),
])
def test_dose_numbers_are_caught(text, blocked):
    assert bool(main.DOSE_RE.search(text)) is blocked


@pytest.mark.parametrize("lang, advice", [("th", main.LABEL_ADVICE_TH), ("en", main.LABEL_ADVICE_EN)])
def test_chat_replaces_gemini_dose(monkeypatch, lang, advice):
    class Fake:
        class models:
            generate_content = staticmethod(lambda **_: type("R", (), {"text": "ผสม 30 กรัม / mix 30 g"})())

    monkeypatch.setattr(main, "get_gemini_client", lambda: Fake)
    assert main.answer_farmer_question("ผสมเท่าไร", "Anthracnose", lang) == advice


def test_no_dose_reaches_users(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "")
    shown = [json.dumps(build_diagnosis_flex(d), ensure_ascii=False) for d in main.DISEASES.values()]
    shown += [json.dumps(build_diseases_carousel(main.DISEASES), ensure_ascii=False), json.dumps(build_guide_flex(), ensure_ascii=False), client.get("/api/diseases").text]
    for d in main.DISEASES:
        for lang in ("th", "en"):
            for q in ("ถัง 200 ลิตรใช้เท่าไหร่", "ใกล้เก็บลูกแล้ว", "how much?", "ทำยังไงดี"):
                shown.append(main.answer_farmer_question(q, d, lang))
    assert not [m.group() for t in shown if (m := main.DOSE_RE.search(t))]


def _jpeg(img):
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=95)
    return buf.getvalue()


def test_photo_issue_flags_only_bad_photos():
    img = Image.open(MEALY).convert("RGB")
    small = img.resize((256, 256))
    assert main.photo_issue(img) is None
    assert main.photo_issue(small.filter(ImageFilter.GaussianBlur(3))) == "blurry"
    assert main.photo_issue(small.point(lambda v: int(v * 0.15))) == "dark"
    assert main.photo_issue(Image.new("RGB", (1, 1000), "white")) is None


def test_predict_reports_photo_issue(monkeypatch):
    monkeypatch.setattr(main, "gemini_verify_image", lambda _b, _l="th": None)
    dark = _jpeg(Image.open(MEALY).convert("RGB").point(lambda v: int(v * 0.15)))
    assert client.post("/api/predict", files={"file": ("d.jpg", dark, "image/jpeg")}).json()["photo_issue"] == "dark"
    assert client.post("/api/predict", files={"file": ("m.jpg", MEALY.read_bytes(), "image/jpeg")}).json()["photo_issue"] is None


@pytest.mark.parametrize("change, expected, unexpected", [
    ({"photo_issue": "blurry"}, "ภาพเบลอเกินไป", "มีแผลคล้ายกัน"),
    ({"disease_id": "Blank Canker"}, "มีแผลคล้ายกัน", "ภาพเบลอ"),
    ({}, "เพลี้ยแป้ง", "มีแผลคล้ายกัน"),
    ({"photo_issue": "dark", "is_custard_apple": False}, "ภาพมืดเกินไป", "ไม่ใช่ใบหรือผลน้อยหน่า"),
])
def test_line_photo_and_similar_disease_hints(monkeypatch, change, expected, unexpected):
    real = main.predict_local
    monkeypatch.setattr(main, "predict_local", lambda b, lang="th": {**real(b, lang), **change})
    monkeypatch.setattr(main, "gemini_verify_image", lambda _b, _l="th": None)
    reply = _line_reply(monkeypatch, {"type": "image", "id": "1"})
    assert expected in reply and unexpected not in reply


def test_every_sample_photo_is_served():
    for disease in main.DISEASES.values():
        assert client.get(disease["sample_img"]).status_code == 200, disease["id"]


def _blank_photo(size, **save):
    buf = io.BytesIO()
    Image.new("RGB", size, (90, 140, 60)).save(buf, "JPEG", **save)
    return buf.getvalue()


def test_photos_are_shrunk_upright_and_lose_location():
    exif = Image.Exif()
    exif[0x0112] = 6  # taken with the phone turned
    exif.get_ifd(0x8825)[1] = "N"  # GPS
    raw = _blank_photo((4032, 3024), exif=exif)
    photo = main.open_photo(raw)
    assert max(photo.size) <= 1600 and photo.height > photo.width
    with Image.open(io.BytesIO(main.photo_jpeg(raw, 768))) as sent:
        assert max(sent.size) == 768 and not sent.getexif()


def test_oversized_photos_get_a_clear_answer(monkeypatch):
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 1000)  # anything over twice this counts as a decompression bomb
    assert client.post("/api/predict", files={"file": ("b.jpg", _blank_photo((300, 300)), "image/jpeg")}).status_code == 400
    monkeypatch.setattr(main, "MAX_UPLOAD_BYTES", 10)
    res = client.post("/api/predict", files={"file": ("b.jpg", _blank_photo((30, 30)), "image/jpeg")})
    assert res.status_code == 413 and "15 MB" in res.json()["detail"]


def test_feedback_rejects_unknown_disease():
    assert client.post("/api/feedback", data={"predicted_id": "x", "is_correct": "true"}).status_code == 400


def test_line_replies_even_when_something_breaks(monkeypatch):
    monkeypatch.setattr(main, "predict_local", lambda *_: 1 / 0)
    assert "ส่งรูปหรือข้อความเดิมมาใหม่" in _line_reply(monkeypatch, {"type": "image", "id": "1"})


@pytest.mark.parametrize("question, expected", [
    ("แล้วแอนแทรคโนสดูแลยังไง", "Anthracnose"), ("เพลี้ยแป้งป้องกันยังไง", "Mealy Bug"), ("ดิพโพลเดียคืออะไร", "Diplodia Rot"),
    ("ใบจุดทำไงดี", "Leaf spot on Leaves"), ("how to stop MEALYBUG", "Mealy Bug"), ("ฝนตกพ่นได้ไหม", None),
])
def test_question_names_its_own_disease(question, expected):
    assert main.mentioned_disease(question) == expected


def test_named_disease_beats_the_last_scan():
    assert "แอนแทรคโนส" in main.answer_farmer_question("แอนแทรคโนสป้องกันยังไง", "Mealy Bug")


@pytest.mark.parametrize("question, poison", [
    ("ลูกชายเผลอกินยาแมนโคเซบเข้าไปทำไงดี", True), ("ฉีดยาแล้วเวียนหัวคลื่นไส้ ตาพร่า", True), ("น้ำยากระเด็นเข้าตา", True),
    ("Pesticide splashed into my eyes, what do I do?", True), ("my son swallowed it", True),
    ("ใช้ยาอะไรดี", False), ("เพลี้ยดูดกินน้ำเลี้ยงไหม", False), ("ยาแมนโคเซบใช้ยังไง", False), ("พ่นแล้วกินผลได้เมื่อไร", False), ("spray on my fruit?", False),
])
def test_poisoning_gets_the_emergency_numbers(question, poison):
    answer = main.answer_farmer_question(question, "Anthracnose", "en" if question.isascii() else "th")
    assert ("1669" in answer and "1367" in answer) is poison


@pytest.mark.parametrize("text, dose", [
    ("ใส่ยี่สิบซีซีต่อถัง", True), ("ผสม 1:500", True), ("1 ต่อ 1000", True), ("200 ppm", True), ("เว้นสิบวันก่อนเก็บ", True),
    ("แมนโคเซบ 80% WP", False), ("ไม่ถูก 100% เสมอไป", False), ("โทร 1669", False),
])
def test_dose_filter_reads_words_and_ratios(text, dose):
    assert bool(main.DOSE_RE.search(text)) is dose
