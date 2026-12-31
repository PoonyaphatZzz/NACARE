"""Elder-friendly LINE Messaging API helpers and Flex Message builders for NaCare."""

import base64
import hashlib
import hmac
import json
from typing import Any
from urllib.parse import quote

import httpx

RISK_BADGES = {
    "high": "🚨 ความเสี่ยงสูง (รีบจัดการ)",
    "med": "⚠️ เฝ้าระวัง (ปานกลาง)",
    "ok": "✅ ปลอดภัย (สุขภาพดี)",
}

PART_LABELS = {
    "fruit": "🍈 อาการที่ผล",
    "leaf": "🌿 อาการที่ใบ",
    "healthy": "🌱 สุขภาพดี",
}


def verify_line_signature(body: bytes, signature: str, channel_secret: str) -> bool:
    """Verify LINE X-Line-Signature header using HMAC-SHA256."""
    if not channel_secret or not signature:
        return False
    digest = hmac.new(channel_secret.encode("utf-8"), body, hashlib.sha256).digest()
    expected = base64.b64encode(digest).decode("utf-8")
    return hmac.compare_digest(expected, signature)


async def fetch_line_image(message_id: str, access_token: str) -> bytes:
    """Download an image sent by a user from LINE Content API."""
    url = f"https://api-data.line.me/v2/bot/message/{message_id}/content"
    headers = {"Authorization": f"Bearer {access_token}"}
    async with httpx.AsyncClient(timeout=20.0) as client:
        resp = await client.get(url, headers=headers)
        if resp.status_code >= 400:
            print(f"LINE_API_ERROR {resp.status_code}: {resp.text}", flush=True)
        resp.raise_for_status()
        return resp.content


async def reply_line_messages(
    reply_token: str, messages: list[dict[str, Any]], access_token: str
) -> None:
    """Send reply messages to LINE Messaging API."""
    if not access_token or not reply_token:
        return
    headers = {
        "Authorization": f"Bearer {access_token}",
        "Content-Type": "application/json",
    }
    payload = {"replyToken": reply_token, "messages": messages[:5]}
    async with httpx.AsyncClient(timeout=15.0) as client:
        resp = await client.post(
            "https://api.line.me/v2/bot/message/reply",
            headers=headers,
            content=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        )
        if resp.status_code >= 400:
            print(f"LINE_API_ERROR {resp.status_code}: {resp.text}", flush=True)
        resp.raise_for_status()


def default_quick_reply() -> dict[str, Any]:
    """Keep Quick Reply strictly to camera & gallery; Rich Menu handles diseases & seasons."""
    return {
        "items": [
            {"type": "action", "action": {"type": "camera", "label": "ถ่ายรูปตรวจโรค"}},
            {"type": "action", "action": {"type": "cameraRoll", "label": "เลือกรูปจากเครื่อง"}},
        ]
    }


def build_guide_flex() -> dict[str, Any]:
    """Easy-to-read 3-step guide Flex Message for elderly farmers."""
    return {
        "type": "flex",
        "altText": "วิธีการใช้งาน NACARE ง่ายๆ 3 ขั้นตอน",
        "contents": {
            "type": "bubble",
            "size": "mega",
            "header": {
                "type": "box",
                "layout": "vertical",
                "backgroundColor": "#1B4332",
                "paddingAll": "18px",
                "contents": [
                    {"type": "text", "text": "📘 วิธีตรวจโรคน้อยหน่า (ง่ายๆ 3 ขั้น)", "color": "#FFFFFF", "weight": "bold", "size": "lg", "wrap": True}
                ],
            },
            "body": {
                "type": "box",
                "layout": "vertical",
                "spacing": "md",
                "paddingAll": "18px",
                "contents": [
                    {"type": "text", "text": "1. กดปุ่ม '📷 ถ่ายรูปตรวจโรค' ด้านล่าง", "weight": "bold", "size": "md", "color": "#1B4332", "wrap": True},
                    {"type": "text", "text": "จ่อกล้องให้เห็นจุดดำหรือใบที่มีอาการชัดๆ (หลีกเลี่ยงย้อนแสง)", "size": "sm", "color": "#444444", "wrap": True},
                    {"type": "separator"},
                    {"type": "text", "text": "2. ส่งรูปเข้ามาในแชทนี้ได้เลย", "weight": "bold", "size": "md", "color": "#1B4332", "wrap": True},
                    {"type": "text", "text": "รอสักครู่ ระบบจะบอกชื่อโรค ระดับความเสี่ยง และวิธีแก้ให้ทันที รูปจะถูกส่งให้ Google Gemini ช่วยดูด้วย อย่าถ่ายติดหน้าคนหรือข้อมูลส่วนตัว", "size": "sm", "color": "#444444", "wrap": True},
                    {"type": "separator"},
                    {"type": "text", "text": "3. กดปุ่มถามต่อได้เลย ไม่ต้องพิมพ์ยาว", "weight": "bold", "size": "md", "color": "#1B4332", "wrap": True},
                    {"type": "text", "text": "เช่น ถามวิธีป้องกัน หรือฝนตกบ่อยควรดูแลอย่างไร", "size": "sm", "color": "#444444", "wrap": True},
                ],
            },
        },
        "quickReply": default_quick_reply(),
    }


# Doses are hidden until an agriculture officer confirms them against registered labels
LABEL_ADVICE = "ผสมและเว้นระยะก่อนเก็บตามฉลากที่ขึ้นทะเบียน หรือถามเจ้าหน้าที่เกษตรใกล้บ้าน"


PHOTO_WARNINGS = {
    "dark": "ภาพมืดเกินไป ผลอาจคลาดเคลื่อน ลองถ่ายใหม่ในที่สว่างนะครับ",
    "blurry": "ภาพเบลอเกินไป ผลอาจคลาดเคลื่อน ลองถือกล้องนิ่งๆ แตะโฟกัสที่แผล แล้วถ่ายใหม่นะครับ",
}
SIMILAR_FRUIT = {"Anthracnose", "Blank Canker", "Leaf spot on fruit"}
SIMILAR_FRUIT_HINT = "แอนแทรคโนส แคงเคอร์ และจุดบนผล มีแผลคล้ายกันและ AI สับสนได้ ลองถ่ายอีกมุมให้เห็นทั้งผลและแผลชัดๆ เพื่อเทียบผลนะครับ"


def build_diagnosis_flex(disease: dict[str, Any], status: str | None = None, note: str | None = None, heatmap_urls: dict[str, str] | None = None) -> dict[str, Any]:
    """Elder-friendly disease Flex card. `status` says how sure the scan was; omit it when no photo was scanned."""
    risk_sticker = RISK_BADGES.get(disease.get("risk", "med")) or disease.get("risk_label", "เฝ้าระวัง")
    part_sticker = PART_LABELS.get(disease.get("part", "fruit"), "")

    dose_text = "✅ ยังไม่จำเป็นต้องพ่นสารเคมี ดูแลตามปกติครับ"
    if disease.get("part") != "healthy":
        dose_text = f"💊 {disease['drug_name']}\n{LABEL_ADVICE}"

    body_contents: list[dict[str, Any]] = []
    if part_sticker:
        body_contents.append({"type": "text", "text": part_sticker, "size": "sm", "color": "#2D6A4F", "weight": "bold"})
    body_contents.extend([
        {"type": "text", "text": disease["th"], "weight": "bold", "size": "xl", "color": "#1B241E", "wrap": True},
    ])
    if status:
        body_contents.append({"type": "text", "text": status, "size": "sm", "color": "#5C665F", "wrap": True})
    if heatmap_urls and heatmap_urls.get("color"):
        heatmap_url = heatmap_urls["color"]
        body_contents.extend([
            {"type": "text", "text": "🌡️ จุดที่ AI มอง", "weight": "bold", "size": "md", "color": "#1B4332", "margin": "md"},
            {"type": "image", "url": heatmap_url, "size": "full", "aspectRatio": "1:1", "aspectMode": "fit", "action": {"type": "uri", "label": "ดูภาพใหญ่", "uri": heatmap_url}},
            {"type": "text", "text": "สีแดงคือจุดที่มีผลต่อคำตอบของ AI มากที่สุด ไม่ใช่ตำแหน่งแผลที่ยืนยันแล้ว", "size": "xs", "color": "#5C665F", "wrap": True},
        ])
        if heatmap_urls.get("dim"):
            body_contents.append({"type": "text", "text": "🔦 ดูแบบไม่มีสีทับแผล", "size": "sm", "color": "#2D6A4F", "weight": "bold", "decoration": "underline", "action": {"type": "uri", "label": "ดูแบบไม่มีสีทับ", "uri": heatmap_urls["dim"]}})
    body_contents.extend([
        {
            "type": "box",
            "layout": "vertical",
            "backgroundColor": "#FAF7F2",
            "cornerRadius": "10px",
            "paddingAll": "12px",
            "margin": "md",
            "spacing": "xs",
            "contents": [
                {"type": "text", "text": "👁️ อาการของโรคนี้", "weight": "bold", "size": "md", "color": "#1B4332"},
                {"type": "text", "text": disease["symptoms"], "size": "md", "color": "#222222", "wrap": True},
            ],
        },
        {
            "type": "box",
            "layout": "vertical",
            "backgroundColor": "#E8F3EC",
            "cornerRadius": "10px",
            "paddingAll": "12px",
            "margin": "sm",
            "spacing": "xs",
            "contents": [
                {"type": "text", "text": "🛡️ วิธีดูแล / ยาแนะนำ", "weight": "bold", "size": "md", "color": "#1B4332"},
                {"type": "text", "text": dose_text, "size": "md", "weight": "bold", "color": "#1B241E", "wrap": True},
                {"type": "text", "text": disease["prevention"], "size": "sm", "color": "#333333", "wrap": True},
            ],
        },
    ])

    if note:
        body_contents.append({"type": "text", "text": f"💡 {note}", "size": "xs", "color": "#5C665F", "wrap": True, "margin": "sm"})

    quick_items = list(default_quick_reply()["items"])
    if disease.get("part") != "healthy":
        quick_items.append({"type": "action", "action": {"type": "message", "label": "ใกล้เก็บลูกแล้ว", "text": "ใกล้เก็บลูกแล้วใช้อะไรดี?"}})

    return {
        "type": "flex",
        "altText": f"{risk_sticker} | {disease['th']}",
        "contents": {
            "type": "bubble",
            "size": "mega",
            "header": {
                "type": "box",
                "layout": "vertical",
                "backgroundColor": disease.get("risk_color", "#1B4332"),
                "paddingAll": "14px",
                "contents": [
                    {"type": "text", "text": risk_sticker, "color": "#FFFFFF", "weight": "bold", "size": "md", "wrap": True}
                ],
            },
            "body": {
                "type": "box",
                "layout": "vertical",
                "spacing": "xs",
                "paddingAll": "16px",
                "contents": body_contents,
            },
        },
        "quickReply": {"items": quick_items[:13]},
    }


def build_diseases_carousel(diseases: dict[str, dict[str, Any]], base_url: str = "") -> dict[str, Any]:
    """Decorated Carousel Flex Message listing the 6 main diseases with risk stickers & English names."""
    bubbles = []
    for key, d in diseases.items():
        if d.get("part") == "healthy":
            continue
        risk_sticker = RISK_BADGES.get(d.get("risk", "med")) or d.get("risk_label", "เฝ้าระวัง")
        part_sticker = PART_LABELS.get(d.get("part", "fruit"), "")
        dose_line = f"💊 {d['drug_name']} (ผสมตามฉลาก)"
        card_body_contents: list[dict[str, Any]] = []
        if part_sticker:
            card_body_contents.append({"type": "text", "text": part_sticker, "size": "xs", "color": "#2D6A4F", "weight": "bold"})
        card_body_contents.extend([
            {"type": "text", "text": d["th"], "weight": "bold", "size": "md", "color": "#1B4332", "wrap": True},
            {
                "type": "box",
                "layout": "vertical",
                "backgroundColor": "#FAF7F2",
                "cornerRadius": "8px",
                "paddingAll": "9px",
                "contents": [
                    {"type": "text", "text": d["symptoms"], "size": "xs", "color": "#333333", "wrap": True, "maxLines": 4},
                ],
            },
            {"type": "text", "text": dose_line, "size": "xs", "weight": "bold", "color": "#1B241E", "wrap": True},
        ])
        bubble: dict[str, Any] = {
            "type": "bubble",
            "size": "kilo",
            "header": {
                "type": "box",
                "layout": "vertical",
                "backgroundColor": d.get("risk_color", "#1B4332"),
                "paddingAll": "11px",
                "contents": [
                    {"type": "text", "text": risk_sticker, "color": "#FFFFFF", "weight": "bold", "size": "sm", "wrap": True}
                ],
            },
            "body": {
                "type": "box",
                "layout": "vertical",
                "spacing": "sm",
                "paddingAll": "14px",
                "contents": card_body_contents,
            },
            "footer": {
                "type": "box",
                "layout": "vertical",
                "paddingAll": "12px",
                "contents": [
                    {
                        "type": "button",
                        "style": "primary",
                        "color": "#1B4332",
                        "height": "sm",
                        "action": {"type": "message", "label": "ดูวิธีรักษา", "text": f"วิธีรักษา {key}"},
                    }
                ],
            },
        }
        if base_url.startswith("https://"):
            img_path = quote(d["sample_img"], safe="/")
            bubble["hero"] = {
                "type": "image",
                "url": f"{base_url.rstrip('/')}{img_path}",
                "size": "full",
                "aspectRatio": "4:3",
                "aspectMode": "cover",
            }
        bubbles.append(bubble)

    return {
        "type": "flex",
        "altText": "โรคสำคัญในน้อยหน่า กดดูวิธีรักษาได้เลย",
        "contents": {"type": "carousel", "contents": bubbles[:10]},
        "quickReply": default_quick_reply(),
    }


def build_seasons_carousel(seasons: list[dict[str, Any]], diseases: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Carousel Flex Message for Rainy / Cool / Hot seasonal disease risk."""
    bubbles = []
    colors = {"rainy": "#1D4ED8", "cool": "#0F766E", "hot": "#B45309"}
    icons = {"rainy": "🌧️", "cool": "❄️", "hot": "☀️"}
    for s in seasons:
        watch_names = ", ".join(diseases[k]["th"] for k in s["watch_diseases"] if k in diseases)
        bubbles.append({
            "type": "bubble",
            "size": "kilo",
            "header": {
                "type": "box",
                "layout": "vertical",
                "backgroundColor": colors.get(s["id"], "#1B4332"),
                "paddingAll": "12px",
                "contents": [{"type": "text", "text": f"{icons.get(s['id'], '')} {s['name']}", "color": "#FFFFFF", "weight": "bold", "size": "md", "wrap": True}],
            },
            "body": {
                "type": "box",
                "layout": "vertical",
                "spacing": "sm",
                "paddingAll": "14px",
                "contents": [
                    {"type": "text", "text": s["summary"], "size": "sm", "color": "#222222", "wrap": True},
                    {"type": "text", "text": f"⚠️ โรคที่ต้องระวัง: {watch_names}", "size": "xs", "weight": "bold", "color": "#1B4332", "wrap": True},
                    {"type": "text", "text": f"🛡️ คำแนะนำ: {s['tip']}", "size": "xs", "color": "#444444", "wrap": True},
                ],
            },
        })

    return {
        "type": "flex",
        "altText": "ความเสี่ยงโรคน้อยหน่าในแต่ละฤดู",
        "contents": {"type": "carousel", "contents": bubbles},
        "quickReply": default_quick_reply(),
    }
