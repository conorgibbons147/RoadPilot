"""Data, state and image helpers for RoadPilot. No API calls in here."""
import base64
import io
import json
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
IMAGES = DATA / "images"
FOLLOWUP = DATA / "followup"

MONTHLY_BUDGET = 12_000
DAMAGE_NAMES = {"D00": "Longitudinal crack", "D10": "Transverse crack", "D20": "Alligator crack", "D40": "Pothole"}
SCORE_PARTS = [("safety_risk", "Safety risk", 40), ("road_class", "Road class", 25),
               ("traffic_volume", "Traffic volume", 20), ("service_gap", "Service-level gap", 15)]


# ---------- state ----------

def new_state():
    """Fresh demo state loaded from data/scenario.json."""
    scenario = json.loads((DATA / "scenario.json").read_text())
    issues = {}
    for d in scenario["detections"]:
        if (IMAGES / d["image"]).exists():
            issues[d["id"]] = {**d, "status": "new", "score": None, "priority": None, "assessment": None}
    return {
        "issues": issues,
        "open_work_orders": scenario["open_work_orders"],
        "crews": scenario["crews"],
        "committed_this_month": scenario["committed_this_month"],
        "work_orders": {},   # id -> draft/approved order
        "messages": [],      # reminders, escalations, notices
        "log": [],           # activity feed
        "day": 0,            # simulated days since work orders were approved
        "usage": {"input": 0, "output": 0, "cache_read": 0, "cost": 0.0},
    }


def log(state, actor, text):
    state["log"].append({"time": datetime.now().strftime("%H:%M:%S"), "actor": actor, "text": text})


def priority_for(score):
    if score >= 75:
        return "P1 Critical"
    if score >= 55:
        return "P2 High"
    if score >= 35:
        return "P3 Medium"
    return "P4 Low"


def budget_used(state):
    """Committed spend plus every work order staff have approved."""
    approved = sum(wo["total"] for wo in state["work_orders"].values() if wo["status"] == "sent")
    return state["committed_this_month"] + approved


# ---------- images ----------

def boxes(image_name):
    """Detector boxes from the RDD2022 Pascal VOC XML: [(label, xmin, ymin, xmax, ymax)]."""
    xml = IMAGES / image_name.replace(".jpg", ".xml")
    if not xml.exists():
        return []
    out = []
    for obj in ET.parse(xml).iter("object"):
        b = obj.find("bndbox")
        out.append((obj.findtext("name"), *(int(float(b.findtext(k))) for k in ("xmin", "ymin", "xmax", "ymax"))))
    return out


def annotated(image_name):
    """Photo with the detector's boxes drawn on, for the UI."""
    img = Image.open(IMAGES / image_name).convert("RGB")
    draw = ImageDraw.Draw(img)
    for label, x1, y1, x2, y2 in boxes(image_name):
        draw.rectangle([x1, y1, x2, y2], outline=(255, 196, 0), width=3)
        draw.text((x1 + 4, max(0, y1 - 12)), label, fill=(255, 196, 0))
    return img


def make_followup(image_name, outcome):
    """Simulated follow-up imagery. 'fixed' = damage areas patched; 'unclear' = blurred, dark capture."""
    FOLLOWUP.mkdir(exist_ok=True)
    out = FOLLOWUP / f"{outcome}_{image_name}"
    img = Image.open(IMAGES / image_name).convert("RGB")
    if outcome == "fixed":
        # fresh asphalt patch: smooth, darker, no cracks
        for _, x1, y1, x2, y2 in boxes(image_name):
            area = (max(0, x1 - 6), max(0, y1 - 6), min(img.width, x2 + 6), min(img.height, y2 + 6))
            patch = img.crop(area).filter(ImageFilter.GaussianBlur(6)).convert("L").point(lambda p: int(p * 0.72))
            mask = Image.new("L", patch.size, 0)
            ImageDraw.Draw(mask).rounded_rectangle([3, 3, patch.width - 4, patch.height - 4], radius=8, fill=255)
            img.paste(patch.convert("RGB"), area[:2], mask.filter(ImageFilter.GaussianBlur(2)))
    else:
        img = img.filter(ImageFilter.GaussianBlur(9)).point(lambda p: int(p * 0.45))
    img.save(out, "JPEG", quality=85)
    return out


def image_block(path_or_img):
    """An image content block for the Claude API (from a file path or a PIL image)."""
    if isinstance(path_or_img, Image.Image):
        buf = io.BytesIO()
        path_or_img.save(buf, "JPEG", quality=85)
        raw = buf.getvalue()
    else:
        raw = Path(path_or_img).read_bytes()
    data = base64.standard_b64encode(raw).decode()
    return {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": data}}


def public_view(issue):
    """Issue fields Claude is allowed to see (no internal UI state)."""
    keys = ["id", "road", "route_type", "county", "district", "gps", "adt", "sensitive_sites",
            "days_since_detected", "detector_label", "detector_confidence", "pass_time"]
    view = {k: issue[k] for k in keys}
    view["detector_label_name"] = DAMAGE_NAMES.get(issue["detector_label"], issue["detector_label"])
    return view

