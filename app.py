"""RoadPilot: Streamlit demo.  Run:  streamlit run app.py"""
import streamlit as st

from roadpilot import agent, core

st.set_page_config(page_title="RoadPilot", page_icon="🛣️", layout="wide")
st.markdown("""
<style>
.badge {display:inline-block;padding:1px 8px;border-radius:10px;font-size:0.75rem;font-weight:600;margin-right:6px}
.agent {background:#e0ecff;color:#1d4ed8} .staff {background:#dcfce7;color:#166534}
.P1 {background:#fee2e2;color:#b91c1c} .P2 {background:#ffedd5;color:#c2410c}
.P3 {background:#fef9c3;color:#a16207} .P4 {background:#e5e7eb;color:#374151}
.feed {font-size:0.85rem;line-height:1.35;margin-bottom:8px}
</style>""", unsafe_allow_html=True)

if "state" not in st.session_state:
    st.session_state.state = core.new_state()
S = st.session_state.state


def badge(text, cls):
    return f"<span class='badge {cls}'>{text}</span>"


def prio_badge(p):
    return badge(p, p.split()[0]) if p else ""


def run(stage, label):
    """Run an agent stage with a live step list."""
    with st.status(f"RoadPilot agent: {label}…", expanded=True) as box:
        def step(name, args):
            target = args.get("detection_id") or args.get("work_order_id") or ", ".join(args.get("issue_ids", []))
            st.write(f"🔧 `{name}` {target}")
        try:
            summary = agent.run_stage(S, stage, on_step=step)
            box.update(label=f"Done: {label}", state="complete")
            if summary:
                st.info(summary)
        except Exception as e:
            box.update(label="Agent error", state="error")
            st.error(f"{type(e).__name__}: {e}")
            return
    st.rerun()


# ---------------- sidebar ----------------
with st.sidebar:
    st.title("🛣️ RoadPilot")
    st.caption("AI agent for DOT road-maintenance detections. It triages, drafts and follows up; staff approve.")
    used = core.budget_used(S)
    st.metric("Monthly repair budget used", f"${used:,.0f} / ${core.MONTHLY_BUDGET:,}")
    st.progress(min(used / core.MONTHLY_BUDGET, 1.0))
    st.divider()
    u = S["usage"]
    st.caption(f"Model: `{agent.MODEL}` · effort `{agent.EFFORT}`")
    st.caption(f"API usage this session: {u['input']:,} in / {u['output']:,} out tokens · ≈ ${u['cost']:.3f}")
    if st.button("Reset demo", use_container_width=True):
        st.session_state.state = core.new_state()
        st.rerun()
    st.divider()
    st.caption("Road photos: **RDD2022** United States subset (Arya et al., 2022; "
               "github.com/sekilab/RoadDamageDetector). Road context, crews and costs are simulated.")

main, feed = st.columns([3, 1], gap="large")

# ---------------- activity feed ----------------
with feed:
    st.subheader("Activity")
    if not S["log"]:
        st.caption("Nothing yet. Start with Triage.")
    for e in reversed(S["log"][-60:]):
        cls = "agent" if e["actor"] == "Agent" else "staff"
        st.markdown(f"<div class='feed'>{badge(e['actor'], cls)}<small>{e['time']}</small><br>{e['text']}</div>",
                    unsafe_allow_html=True)

with main:
    t1, t2, t3, t4 = st.tabs(["1 · Triage", "2 · Work orders", "3 · Repairs", "4 · Verification"])

# ---------------- 1. triage ----------------
with t1:
    issues = list(S["issues"].values())
    new = [i for i in issues if i["status"] == "new"]
    c1, c2 = st.columns([3, 1])
    c1.markdown(f"**Overnight detection batch:** {len(issues)} detections from the CV system · {len(new)} untriaged")
    if c2.button("▶ Run triage agent", type="primary", disabled=not new, use_container_width=True):
        run("triage", "triaging overnight batch")

    def detail(i):
        """The 'detail drawer': photo, context and why the issue got its score."""
        with st.expander(f"{i['id']} · {i['road']}" + (f" · {i['score']}/100" if i["score"] is not None else "")):
            a, b = st.columns([1, 1])
            a.image(core.annotated(i["image"]), caption=f"Detector: {i['detector_label']} "
                    f"({core.DAMAGE_NAMES.get(i['detector_label'])}) · confidence {i['detector_confidence']:.2f}")
            b.markdown(f"**{i['route_type']}** · {i['county']} Co. · {i['district']} District  \n"
                       f"ADT **{i['adt']:,}** · detected {i['days_since_detected']} days ago  \n"
                       f"Nearby: {', '.join(i['sensitive_sites']) or 'none'}  \n"
                       f"GPS {i['gps'][0]:.4f}, {i['gps'][1]:.4f}")
            if i["score"] is not None:
                seen = core.DAMAGE_NAMES.get(i.get("damage_seen"), i.get("damage_seen"))
                b.markdown(f"**Agent sees:** {seen} ({i.get('severity')})")
                for key, name, cap in core.SCORE_PARTS:
                    b.progress(i["parts"][key] / cap, text=f"{name}: {i['parts'][key]}/{cap}")
            if i["assessment"]:
                b.markdown(f"**Why:** {i['assessment']}")
            if i.get("review_reason"):
                b.warning(f"Sent to staff review: {i['review_reason']}")
            if i.get("override"):
                b.success(f"Staff override: {i['override']}")

    def staff_controls(i):
        k = i["id"]
        a, b, c = st.columns([1, 1, 2])
        if a.button("Approve", key=f"ap{k}"):
            i["status"] = "approved"
            core.log(S, "Staff", f"Approved {k} ({i['priority']}).")
            st.rerun()
        if b.button("Reject", key=f"rj{k}"):
            i["status"] = "rejected"
            core.log(S, "Staff", f"Rejected {k}.")
            st.rerun()
        with c.popover("Override priority"):
            p = st.selectbox("New priority", ["P1 Critical", "P2 High", "P3 Medium", "P4 Low"], key=f"op{k}")
            reason = st.text_input("Reason (required)", key=f"or{k}")
            if st.button("Save & approve", key=f"os{k}", disabled=not reason.strip()):
                old = i["priority"]
                i.update(priority=p, status="approved", override=f"{old} → {p}: {reason}")
                core.log(S, "Staff", f"Overrode {k} {old} → {p} ({reason}) and approved.")
                st.rerun()

    scored = sorted([i for i in issues if i["status"] in ("scored", "needs_review")], key=lambda i: -i["score"])
    review = [i for i in scored if i["status"] == "needs_review"]
    ready = [i for i in scored if i["status"] == "scored"]

    if review:
        st.markdown(f"#### ⚠️ Staff review ({len(review)})")
        for i in review:
            st.markdown(f"{prio_badge(i['priority'])} **{i['id']}** · {i['road']} · {i['score']}/100", unsafe_allow_html=True)
            detail(i)
            staff_controls(i)

    if ready:
        h, btn = st.columns([3, 1])
        h.markdown(f"#### Prioritized queue ({len(ready)})")
        if btn.button("Approve all", use_container_width=True):
            for i in ready:
                i["status"] = "approved"
            core.log(S, "Staff", f"Approved {len(ready)} issues: {', '.join(i['id'] for i in ready)}.")
            st.rerun()
        for i in ready:
            st.markdown(f"{prio_badge(i['priority'])} **{i['id']}** · {i['road']} · **{i['score']}/100**",
                        unsafe_allow_html=True)
            detail(i)
            staff_controls(i)

    done = [i for i in issues if i["status"] in ("approved", "rejected")]
    if done:
        st.markdown("#### Decided")
        for i in sorted(done, key=lambda i: i["status"]):
            mark = "✅ Approved" if i["status"] == "approved" else "✖️ Rejected"
            st.markdown(f"{mark} · {prio_badge(i['priority'])} **{i['id']}** · {i['road']}", unsafe_allow_html=True)
            detail(i)

    skipped = [i for i in issues if i["status"] in ("duplicate", "on_open_wo")]
    if skipped:
        st.markdown("#### Filtered out by the agent")
        for i in skipped:
            st.markdown(f"- **{i['id']}** · {i['road']}: {i['assessment']}")

    if new and len(new) < len(issues):
        st.caption(f"Untriaged: {', '.join(i['id'] for i in new)}")
    if len(new) == len(issues):
        for i in issues:
            detail(i)

# ---------------- 2. work orders ----------------
with t2:
    used_ids = {x for wo in S["work_orders"].values() for x in wo["issue_ids"]}
    waiting = [i for i in S["issues"].values() if i["status"] == "approved" and i["id"] not in used_ids]
    c1, c2 = st.columns([3, 1])
    c1.markdown(f"**{len(waiting)} approved issues** waiting for a work order · budget remaining "
                f"**${core.MONTHLY_BUDGET - core.budget_used(S):,.0f}**")
    if c2.button("▶ Draft work orders", type="primary", disabled=not waiting, use_container_width=True):
        run("work_orders", "drafting work orders")
    if not S["work_orders"]:
        st.caption("Approve issues in Triage, then let the agent draft work orders. RoadPilot never dispatches crews itself.")

    for wo in S["work_orders"].values():
        status = {"draft": "📝 Draft: awaiting staff approval", "held": "⛔ Held: would exceed monthly budget",
                  "sent": f"📤 Approved → sent to {wo['route_to']}", "rejected": "✖️ Rejected"}[wo["status"]]
        with st.container(border=True):
            st.markdown(f"**{wo['id']}** · {wo['crew_name']} · **${wo['total']:,.0f}** · {status}")
            roads = ", ".join(f"{x} ({S['issues'][x]['road']})" for x in wo["issue_ids"])
            st.markdown(f"Issues: {roads}")
            a, b, c = st.columns(3)
            a.markdown(f"**Crew:** {wo['crew_size']} people · {wo['hours_on_site']} h on site  \n"
                       f"**Window:** {wo['work_window']}")
            b.markdown(f"**Equipment:** {', '.join(wo['equipment'])}  \n**Traffic control:** {wo['traffic_control']}")
            c.markdown(f"Labor ${wo['labor_cost']:,.0f} · Materials ${wo['materials_cost']:,.0f} · "
                       f"Equipment ${wo['equipment_cost']:,.0f}  \n**Routes to:** {wo['route_to']}")
            st.caption(wo["rationale"])
            if wo["status"] in ("draft", "held"):
                x, y, _ = st.columns([1.3, 1, 2])
                label = "Approve & send" if wo["status"] == "draft" else "Approve over budget (staff override)"
                if x.button(label, key=f"wa{wo['id']}", type="primary" if wo["status"] == "draft" else "secondary"):
                    wo["status"] = "sent"
                    wo["job"] = {"status": "scheduled", "due_day": 3, "escalated": None}
                    note = " despite budget hold" if label.startswith("Approve over") else ""
                    core.log(S, "Staff", f"Approved {wo['id']}{note}; sent to {wo['route_to']}.")
                    st.rerun()
                if y.button("Reject", key=f"wr{wo['id']}"):
                    wo["status"] = "rejected"
                    core.log(S, "Staff", f"Rejected {wo['id']}.")
                    st.rerun()

# ---------------- 3. repairs ----------------
JOB_ICON = {"scheduled": "🗓️ Scheduled", "in_progress": "🚧 In progress", "overdue": "🔴 Overdue",
            "completed": "✅ Crew reports complete", "closed": "🔒 Closed"}


def advance_days():
    """Simulate crews: job 1 done (clear fix), job 2 runs late, job 3 done (unclear follow-up photo), others in progress.
    Advancing again finishes whatever is still in progress."""
    S["day"] += 3
    jobs = [wo for wo in S["work_orders"].values() if wo["job"] and wo["job"]["status"] in ("scheduled", "in_progress")]
    for n, wo in enumerate(jobs):
        outcome = ["fixed", "overdue", "unclear"][n] if n < 3 and wo["job"]["status"] == "scheduled" else (
            "fixed" if wo["job"]["status"] == "in_progress" else "in_progress")
        if outcome in ("fixed", "unclear"):
            wo["job"]["status"] = "completed"
            for iid in wo["issue_ids"]:
                S["issues"][iid]["followup"] = str(core.make_followup(S["issues"][iid]["image"], outcome))
        elif outcome == "overdue":
            wo["job"]["status"] = "overdue"
        else:
            wo["job"].update(status="in_progress", due_day=S["day"] + 1)
    core.log(S, "Staff", f"Simulation: advanced 3 days (day {S['day']}).")


with t3:
    jobs = [wo for wo in S["work_orders"].values() if wo["job"]]
    c1, c2, c3 = st.columns([2, 1, 1])
    c1.markdown(f"**Day {S['day']}** since approval · {len(jobs)} jobs")
    if c2.button("⏩ Advance 3 days", disabled=not jobs, use_container_width=True):
        advance_days()
        st.rerun()
    if c3.button("▶ Check jobs", type="primary", disabled=not jobs, use_container_width=True):
        run("repairs", "checking repair jobs")
    if not jobs:
        st.caption("Approve work orders first. Then advance time to simulate crews and let the agent follow up.")
    for wo in jobs:
        esc = f" · escalated: {wo['job']['escalated']}" if wo["job"].get("escalated") else ""
        st.markdown(f"**{wo['id']}** · {wo['crew_name']} · {JOB_ICON[wo['job']['status']]} · due day {wo['job']['due_day']}{esc}")
    if S["messages"]:
        st.markdown("#### Messages & drafts")
        for m in reversed(S["messages"]):
            with st.expander(f"{m['kind']} · {m['wo']} → {m['to']} · {m['subject']}"):
                st.write(m["body"])

# ---------------- 4. verification ----------------
with t4:
    done = [wo for wo in S["work_orders"].values() if wo["job"] and wo["job"]["status"] in ("completed", "closed")]
    pending = [wo for wo in done if not wo["verification"]]
    c1, c2 = st.columns([3, 1])
    c1.markdown(f"**{len(done)} completed jobs** · {len(pending)} awaiting verification")
    if c2.button("▶ Verify repairs", type="primary", disabled=not pending, use_container_width=True):
        run("verification", "comparing before/after imagery")
    if not done:
        st.caption("Advance time on the Repairs tab until crews report jobs complete.")
    for wo in done:
        v = wo["verification"]
        head = "⏳ Awaiting verification" if not v else ("🔒 Closed by agent" if v["result"] == "closed" else
                                                       "👀 Needs staff check" if v["result"] == "staff" else f"Staff: {v['result']}")
        with st.container(border=True):
            st.markdown(f"**{wo['id']}** · {wo['crew_name']} · {head}")
            for iid in wo["issue_ids"]:
                i = S["issues"][iid]
                a, b = st.columns(2)
                a.image(core.annotated(i["image"]), caption=f"{iid} before (detection)")
                b.image(i["followup"], caption=f"{iid} after (simulated follow-up imagery)")
            if v:
                st.markdown(f"**Agent:** {v['reason']}")
            if v and v["result"] == "staff":
                x, y, _ = st.columns([1, 1, 2])
                if x.button("Confirm fixed & close", key=f"vc{wo['id']}"):
                    wo["verification"]["result"] = "closed by staff"
                    wo["job"]["status"] = "closed"
                    core.log(S, "Staff", f"Confirmed {wo['id']} fixed after manual check; closed.")
                    st.rerun()
                if y.button("Reopen job", key=f"vr{wo['id']}"):
                    wo["verification"]["result"] = "reopened by staff"
                    wo["job"]["status"] = "in_progress"
                    core.log(S, "Staff", f"Reopened {wo['id']}: repair not confirmed.")
                    st.rerun()
