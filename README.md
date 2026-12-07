# RoadPilot

A Streamlit demo of an AI agent for state DOT road maintenance. It sits downstream of a computer-vision
detector: Claude triages the overnight detections, drafts work orders, follows up on repairs and verifies
fixes, while staff approve every step.

## Run it

```bash
source .venv/bin/activate          # first time: python3 -m venv .venv && pip install -r requirements.txt
streamlit run app.py
```

`.env` must contain `ANTHROPIC_API_KEY=...` (it is gitignored).

## Demo flow

1. **Triage**: *Run triage agent*. Claude removes the duplicate, matches the open work order, looks at each
   photo and scores it (safety /40, road class /25, traffic /20, service gap /15). Open any row for the detail
   drawer. Approve, reject or override priority (a reason is required).
2. **Work orders**: *Draft work orders*. Claude groups issues by crew and estimates cost. Drafts over the $12k
   monthly budget are held. Approving routes the order to the AHQ superintendent or contract administrator.
3. **Repairs**: *Check jobs* (public notices), then *Advance 3 days* to simulate crews (one finishes, one runs
   late, one finishes with a bad photo) and *Check jobs* again (reminders, escalations, internal email).
4. **Verification**: *Verify repairs*. Claude compares before/after photos, closes clear fixes and sends
   unclear ones to staff.

The activity feed on the right labels every action **Agent** or **Staff**. *Reset demo* in the sidebar
starts over.

## Settings

Environment variables (optional, in `.env`):

- `ROADPILOT_MODEL`: default `claude-haiku-5-5`; use `claude-sonnet-5-5` for the final demo
- `ROADPILOT_EFFORT`: `low` / `medium` (default) / `high`

A full run of all four stages costs about $0.02 on Haiku. The sidebar shows the running cost.

## Files

- `app.py`: Streamlit UI
- `roadpilot/agent.py`: the agent loop, stage briefs and tools
- `roadpilot/core.py`: demo state, scoring helpers, images
- `data/scenario.json`: detections with Virginia context, open work orders, crews (invented)
- `data/images/`: RDD2022 photos and labels (`scripts/fetch_images.py` downloads them)

## Credit

Road photos and damage labels: **RDD2022** United States subset, from D. Arya et al., *RDD2022: A multi-national
image dataset for automatic Road Damage Detection* (2022),
[sekilab/RoadDamageDetector](https://github.com/sekilab/RoadDamageDetector). Road names, traffic counts, crews and
costs are invented for the demo.
