"""The RoadPilot agent: a tool-use loop where Claude decides which tools to call.

Each stage (triage, work orders, repairs, verification) gives Claude a short brief and a
small set of tools. Tools are plain Python that read/change the demo state. Claude never
approves anything: approvals are buttons for staff in the UI.
"""
import json
import math
import os

import anthropic
from dotenv import load_dotenv

from . import core

load_dotenv(core.ROOT / ".env")

MODEL = os.getenv("ROADPILOT_MODEL", "claude-haiku-5-5")
EFFORT = os.getenv("ROADPILOT_EFFORT", "medium")
MAX_TURNS = 20
PRICES = {"claude-haiku-5-5": (0.10, 0.50), "claude-sonnet-5-5": (2.00, 10.00)}  # $ per 1M input/output tokens

_client = None


def client():
    global _client
    if _client is None:
        _client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from the environment (.env)
    return _client


# ---------- tool definition helper ----------

def tool(name, description, **props):
    """Strict tool schema: every listed property is required."""
    return {
        "name": name,
        "description": description,
        "strict": True,
        "input_schema": {"type": "object", "properties": props, "required": list(props), "additionalProperties": False},
    }


S = {"type": "string"}
I = {"type": "integer"}
N = {"type": "number"}
B = {"type": "boolean"}
STRS = {"type": "array", "items": {"type": "string"}}


def text_result(obj):
    return json.dumps(obj, indent=1)


def miles(a, b):
    """Rough distance in miles between two [lat, lon] points (fine at road-segment scale)."""
    dlat = (a[0] - b[0]) * 69.0
    dlon = (a[1] - b[1]) * 69.0 * math.cos(math.radians(a[0]))
    return math.hypot(dlat, dlon)


# ======================= STAGE 1: TRIAGE =======================

TRIAGE_BRIEF = """You are RoadPilot, an assistant to Virginia DOT maintenance staff. A computer-vision system has flagged
road damage overnight. Triage the batch:
1. list_detections to see the batch.
2. Find duplicates (same damage seen twice: nearly identical GPS on the same road) and mark them with mark_duplicate.
3. check_open_work_orders for each remaining detection; skip any already covered.
4. For every remaining detection, view_image (the detector's boxes are drawn in yellow) and judge the damage inside
   the boxes yourself (is the headline label right? how severe?). Cracks are often subtle at 640px: score what you can
   see and only call it unclear if the boxed areas really show no damage,
   then call score_detection. Rubric: safety_risk 0-40, road_class 0-25 (Interstate > Primary > Secondary),
   traffic_volume 0-20 (from ADT), service_gap 0-15 (days unaddressed, nearby schools/hospitals).
   Set needs_staff_review=true only if the detector confidence is below 0.6, the boxed areas show no damage, or the
   damage is clearly a different type than the headline label (e.g. cracking labeled as a pothole).
Weigh severity against context: a deep pothole on a quiet road can matter less than cracking on a busy primary.
The photos are sample street-level imagery standing in for this Virginia batch; don't comment on scenery or location.
Keep justifications to 1-2 plain sentences a DOT supervisor can read quickly. Call tools for several detections at
once where you can. Finish with a 2-3 sentence plain-text summary (no tables or lists)."""

TRIAGE_TOOLS = [
    tool("list_detections", "List tonight's detection batch with road context (no images)."),
    tool("view_image", "See the road photo for one detection.", detection_id=S),
    tool("check_open_work_orders", "Find open work orders within ~0.05 miles of a detection.", detection_id=S),
    tool("mark_duplicate", "Mark a detection as a duplicate of another.", detection_id=S, duplicate_of=S, reason=S),
    tool("score_detection", "Record your priority score for a detection.",
         detection_id=S, damage_seen={"type": "string", "enum": ["D00", "D10", "D20", "D40", "none/unclear"]},
         severity={"type": "string", "enum": ["minor", "moderate", "severe"]},
         safety_risk=I, road_class=I, traffic_volume=I, service_gap=I,
         justification=S, needs_staff_review=B, review_reason=S),
]


def t_list_detections(state, _):
    return text_result([core.public_view(i) for i in state["issues"].values() if i["status"] == "new"])


def t_view_image(state, a):
    issue = state["issues"].get(a["detection_id"])
    if not issue:
        return f"Unknown detection {a['detection_id']}"
    found = ", ".join(f"{label} at ({x1},{y1})-({x2},{y2})" for label, x1, y1, x2, y2 in core.boxes(issue["image"]))
    return [core.image_block(core.annotated(issue["image"])),
            {"type": "text", "text": f"{issue['id']}: detector's boxes are drawn in yellow ({found or 'none'}). "
                                     f"Headline label {issue['detector_label']} "
                                     f"({core.DAMAGE_NAMES.get(issue['detector_label'])}), confidence {issue['detector_confidence']}."}]


def t_check_open_work_orders(state, a):
    issue = state["issues"].get(a["detection_id"])
    if not issue:
        return f"Unknown detection {a['detection_id']}"
    near = [wo for wo in state["open_work_orders"] if miles(wo["gps"], issue["gps"]) < 0.05]
    if near:
        issue["status"] = "on_open_wo"
        issue["assessment"] = f"Already covered by open work order {near[0]['id']} ({near[0]['description']})."
        core.log(state, "Agent", f"{issue['id']} matched open work order {near[0]['id']}; no new order needed.")
    return text_result(near or "No open work orders nearby.")


def t_mark_duplicate(state, a):
    issue = state["issues"].get(a["detection_id"])
    if not issue or a["duplicate_of"] not in state["issues"]:
        return "Unknown detection id."
    issue["status"] = "duplicate"
    issue["assessment"] = f"Duplicate of {a['duplicate_of']}: {a['reason']}"
    core.log(state, "Agent", f"{issue['id']} removed as duplicate of {a['duplicate_of']}.")
    return "Marked duplicate."


def t_score_detection(state, a):
    issue = state["issues"].get(a["detection_id"])
    if not issue:
        return f"Unknown detection {a['detection_id']}"
    parts = {}
    for key, _, cap in core.SCORE_PARTS:
        parts[key] = max(0, min(cap, int(a[key])))
    total = sum(parts.values())
    issue.update(score=total, parts=parts, priority=core.priority_for(total), damage_seen=a["damage_seen"],
                 severity=a["severity"], assessment=a["justification"],
                 review_reason=a["review_reason"] if a["needs_staff_review"] else "",
                 status="needs_review" if a["needs_staff_review"] else "scored")
    where = "sent to staff review" if a["needs_staff_review"] else issue["priority"]
    core.log(state, "Agent", f"Scored {issue['id']} ({issue['road']}) {total}/100 → {where}.")
    return f"Recorded {total}/100 ({issue['priority']})."


# ======================= STAGE 2: WORK ORDERS =======================

WO_BRIEF = """You are RoadPilot, an assistant to Virginia DOT maintenance staff. Draft work orders for the issues staff
approved. Use get_approved_issues and get_crews, then call draft_work_order once per group. Group issues that the same
crew can handle in one trip (same county/area). Use contractor crews only for Interstate or limited-access work that
needs heavy traffic control. Estimate crew size, hours on site, equipment, traffic control, and a realistic cost split
using the crew's rates (labor = crew_size x hours x hourly_rate_per_person; materials: crack seal ~$150-400,
patching ~$200-500 per pothole/alligator area; equipment = the crew's daily equipment rate per day on site). Keep it
lean: most orders should be one day on site. Do not draft orders for issues whose repair type is unsettled; mention
them in your summary instead. Pick a work window that
avoids peak traffic and school hours where relevant. The system checks the monthly budget and will hold drafts that
exceed it; you do not dispatch crews. End with a 1-2 sentence plain-text summary (no tables or lists)."""

WO_TOOLS = [
    tool("get_approved_issues", "Approved issues that are not yet on a work order."),
    tool("get_crews", "Crews, their area, type (state or contractor) and rates."),
    tool("draft_work_order", "Create a work order draft for staff approval.",
         issue_ids=STRS, crew_id=S, crew_size=I, hours_on_site=N, equipment=STRS, traffic_control=S,
         labor_cost=N, materials_cost=N, equipment_cost=N, work_window=S, rationale=S),
]


def t_get_approved_issues(state, _):
    used = {i for wo in state["work_orders"].values() for i in wo["issue_ids"]}
    rows = []
    for i in state["issues"].values():
        if i["status"] == "approved" and i["id"] not in used:
            rows.append({**core.public_view(i), "priority": i["priority"], "score": i["score"],
                         "damage_seen": i.get("damage_seen"), "severity": i.get("severity"), "assessment": i["assessment"]})
    return text_result(rows or "No approved issues waiting.")


def t_get_crews(state, _):
    return text_result(state["crews"])


def t_draft_work_order(state, a):
    crew = next((c for c in state["crews"] if c["id"] == a["crew_id"]), None)
    ids = [i for i in a["issue_ids"] if i in state["issues"]]
    if not crew or not ids:
        return "Unknown crew or issues."
    total = round(a["labor_cost"] + a["materials_cost"] + a["equipment_cost"], 2)
    wo_id = f"WO-{3100 + len(state['work_orders']) + 1}"
    pending = sum(w["total"] for w in state["work_orders"].values() if w["status"] == "draft")
    remaining = core.MONTHLY_BUDGET - core.budget_used(state) - pending
    over = total > remaining
    state["work_orders"][wo_id] = {
        "id": wo_id, "issue_ids": ids, "crew_id": crew["id"], "crew_name": crew["name"], "crew_type": crew["type"],
        "route_to": "Contract administrator" if crew["type"] == "contractor" else f"{crew['ahq']} superintendent",
        "crew_size": a["crew_size"], "hours_on_site": a["hours_on_site"], "equipment": a["equipment"],
        "traffic_control": a["traffic_control"], "labor_cost": a["labor_cost"], "materials_cost": a["materials_cost"],
        "equipment_cost": a["equipment_cost"], "total": total, "work_window": a["work_window"],
        "rationale": a["rationale"], "status": "held" if over else "draft", "job": None, "verification": None,
    }
    if over:
        core.log(state, "Agent", f"{wo_id} drafted (${total:,.0f}) but HELD: exceeds remaining budget ${remaining:,.0f}.")
        return f"{wo_id} drafted but held: ${total:,.0f} exceeds remaining monthly budget ${remaining:,.0f}."
    core.log(state, "Agent", f"Drafted {wo_id} for {crew['name']}: {', '.join(ids)} (${total:,.0f}).")
    return f"{wo_id} drafted (${total:,.0f}). Remaining budget after pending drafts: ${remaining - total:,.0f}."


# ======================= STAGE 3: REPAIRS =======================

REPAIR_BRIEF = """You are RoadPilot, an assistant to Virginia DOT maintenance staff. Check on approved repair jobs with
get_jobs. For each job: if it is overdue, escalate_to_staff with a short reason; if it is in progress and due within 1
day, send_reminder to the responsible superintendent/contract administrator. For jobs on Primary or Interstate roads
that are scheduled or in progress, draft_notice a short public notice about lane closures (once per job). For overdue
jobs, also draft an internal email to the district maintenance manager. Keep every message short and plain. Do not
contact the public about overdue jobs. End with a 1-2 sentence plain-text summary (no tables or lists)."""

REPAIR_TOOLS = [
    tool("get_jobs", "Approved work orders with their job status and due day."),
    tool("send_reminder", "Send a reminder about a job to whoever it was routed to.", work_order_id=S, message=S),
    tool("escalate_to_staff", "Escalate a job to DOT staff.", work_order_id=S, reason=S),
    tool("draft_notice", "Draft a public notice or internal email for staff to send.",
         work_order_id=S, audience={"type": "string", "enum": ["public", "internal"]}, subject=S, body=S),
]


def t_get_jobs(state, _):
    rows = []
    for wo in state["work_orders"].values():
        if wo["job"]:
            issues = [state["issues"][i] for i in wo["issue_ids"]]
            rows.append({"work_order_id": wo["id"], "routed_to": wo["route_to"], "crew": wo["crew_name"],
                         "roads": sorted({i["road"] for i in issues}), "route_types": sorted({i["route_type"] for i in issues}),
                         "work_window": wo["work_window"], "traffic_control": wo["traffic_control"],
                         "status": wo["job"]["status"], "due_day": wo["job"]["due_day"], "today": state["day"]})
    return text_result(rows or "No approved jobs yet.")


def _add_message(state, wo_id, kind, to, subject, body):
    state["messages"].append({"wo": wo_id, "kind": kind, "to": to, "subject": subject, "body": body, "day": state["day"]})


def t_send_reminder(state, a):
    wo = state["work_orders"].get(a["work_order_id"])
    if not wo:
        return "Unknown work order."
    _add_message(state, wo["id"], "Reminder", wo["route_to"], f"Reminder: {wo['id']}", a["message"])
    core.log(state, "Agent", f"Sent reminder to {wo['route_to']} about {wo['id']}.")
    return "Reminder sent."


def t_escalate_to_staff(state, a):
    wo = state["work_orders"].get(a["work_order_id"])
    if not wo:
        return "Unknown work order."
    wo["job"]["escalated"] = a["reason"]
    _add_message(state, wo["id"], "Escalation", "DOT maintenance staff", f"Escalation: {wo['id']}", a["reason"])
    core.log(state, "Agent", f"Escalated {wo['id']} to staff: {a['reason']}")
    return "Escalated."


def t_draft_notice(state, a):
    wo = state["work_orders"].get(a["work_order_id"])
    if not wo:
        return "Unknown work order."
    kind = "Public notice (draft)" if a["audience"] == "public" else "Internal email (draft)"
    _add_message(state, wo["id"], kind, "Public" if a["audience"] == "public" else "District maintenance manager",
                 a["subject"], a["body"])
    core.log(state, "Agent", f"Drafted {kind.lower()} for {wo['id']}.")
    return "Draft saved for staff to review and send."


# ======================= STAGE 4: VERIFICATION =======================

VERIFY_BRIEF = """You are RoadPilot, an assistant to Virginia DOT maintenance staff. Crews reported these jobs complete.
Use get_completed_jobs, then view_followup for each one and compare the original detection photo with the follow-up
photo. A completed patch looks like a smoother, darker area of fresh asphalt where the damage was; crack sealing
looks like dark lines filled over the cracks. If the damage is clearly repaired, close_work_order. If the follow-up photo is unclear (blurry, dark, wrong
spot) or damage remains, send_to_staff instead. Explain your call in one sentence. End with a 1-sentence plain-text summary."""

VERIFY_TOOLS = [
    tool("get_completed_jobs", "Jobs crews reported complete that still need verification."),
    tool("view_followup", "See original and follow-up photos for each issue in a job.", work_order_id=S),
    tool("close_work_order", "Close a verified job.", work_order_id=S, reason=S),
    tool("send_to_staff", "Send a job to staff for manual verification.", work_order_id=S, reason=S),
]


def t_get_completed_jobs(state, _):
    rows = [{"work_order_id": wo["id"], "issues": wo["issue_ids"], "crew": wo["crew_name"]}
            for wo in state["work_orders"].values() if wo["job"] and wo["job"]["status"] == "completed" and not wo["verification"]]
    return text_result(rows or "Nothing to verify.")


def t_view_followup(state, a):
    wo = state["work_orders"].get(a["work_order_id"])
    if not wo or not wo["job"] or wo["job"]["status"] != "completed":
        return "No completed job with that id."
    blocks = [{"type": "text", "text": "Note: follow-up imagery in this demo is simulated. Each repaired spot is rendered as "
               "a smooth, darker rectangle of fresh asphalt patch where the damage was. If the photo is sharp and every "
               "damaged spot now shows a patch, the repair is done. A blurry or dark capture can't be verified."}]
    for iid in wo["issue_ids"]:
        issue = state["issues"][iid]
        blocks += [{"type": "text", "text": f"{iid} BEFORE (original detection, {issue.get('damage_seen')}):"},
                   core.image_block(core.IMAGES / issue["image"]),
                   {"type": "text", "text": f"{iid} AFTER (follow-up imagery):"},
                   core.image_block(issue["followup"])]
    return blocks


def t_close_work_order(state, a):
    wo = state["work_orders"].get(a["work_order_id"])
    if not wo:
        return "Unknown work order."
    wo["verification"] = {"result": "closed", "reason": a["reason"]}
    wo["job"]["status"] = "closed"
    core.log(state, "Agent", f"Verified and closed {wo['id']}: {a['reason']}")
    return "Closed."


def t_send_to_staff(state, a):
    wo = state["work_orders"].get(a["work_order_id"])
    if not wo:
        return "Unknown work order."
    wo["verification"] = {"result": "staff", "reason": a["reason"]}
    core.log(state, "Agent", f"Sent {wo['id']} to staff for verification: {a['reason']}")
    return "Sent to staff."


# ======================= the loop =======================

STAGES = {
    "triage": (TRIAGE_BRIEF, TRIAGE_TOOLS, "Triage tonight's detection batch."),
    "work_orders": (WO_BRIEF, WO_TOOLS, "Draft work orders for the approved issues."),
    "repairs": (REPAIR_BRIEF, REPAIR_TOOLS, "Check on repair jobs."),
    "verification": (VERIFY_BRIEF, VERIFY_TOOLS, "Verify the completed jobs."),
}
HANDLERS = {name[2:]: fn for name, fn in globals().items() if name.startswith("t_")}


def _track_usage(state, usage):
    u = state["usage"]
    cache_read = getattr(usage, "cache_read_input_tokens", 0) or 0
    cache_write = getattr(usage, "cache_creation_input_tokens", 0) or 0
    u["input"] += usage.input_tokens + cache_read + cache_write
    u["output"] += usage.output_tokens
    u["cache_read"] += cache_read
    pin, pout = PRICES.get(MODEL, (2.0, 10.0))
    u["cost"] += (usage.input_tokens + cache_write * 1.25 + cache_read * 0.1) * pin / 1e6 + usage.output_tokens * pout / 1e6


def _call(system, tools, messages):
    params = dict(model=MODEL, max_tokens=16000, system=system, tools=tools, messages=messages,
                  output_config={"effort": EFFORT}, cache_control={"type": "ephemeral"})
    if MODEL == "claude-sonnet-5-5":
        # If Sonnet declines a request, the API retries on a fallback model instead of failing the demo.
        return client().beta.messages.create(**params, betas=["server-side-fallback-2026-07-01"], fallbacks="default")
    return client().messages.create(**params)


def run_stage(state, stage, on_step=None):
    """Run one stage's agent loop. Returns Claude's final summary text."""
    system, tools, kickoff = STAGES[stage]
    messages = [{"role": "user", "content": kickoff}]
    for _ in range(MAX_TURNS):
        response = _call(system, tools, messages)
        _track_usage(state, response.usage)
        messages.append({"role": "assistant", "content": response.content})

        if response.stop_reason == "refusal":
            core.log(state, "Agent", "The model declined this step; please handle it manually.")
            return "The model declined this request."
        if response.stop_reason != "tool_use":
            summary = "".join(b.text for b in response.content if b.type == "text").strip()
            if summary:
                core.log(state, "Agent", summary)
            return summary

        results = []
        for block in response.content:
            if block.type != "tool_use":
                continue
            if on_step:
                on_step(block.name, block.input)
            try:
                output = HANDLERS[block.name](state, block.input)
                results.append({"type": "tool_result", "tool_use_id": block.id, "content": output})
            except Exception as e:  # report tool errors back to Claude instead of crashing the demo
                results.append({"type": "tool_result", "tool_use_id": block.id, "content": f"Error: {e}", "is_error": True})
        messages.append({"role": "user", "content": results})

    core.log(state, "Agent", f"Stopped after {MAX_TURNS} steps (safety limit).")
    return "Stopped at the step limit."
