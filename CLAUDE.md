# RoadPilot — project context

## What this is
RoadPilot is a working demo for a UVA class team project, "P4: Agentic AI for the Workplace." The assignment is to ideate, user-test, and pitch an agentic AI service for a real workplace. This demo is the functional version of an earlier mockup.

## The concept
RoadPilot is an AI agent for state Departments of Transportation (DOTs). It sits **downstream** of existing computer-vision road-maintenance detection systems (e.g., Blyncsy). Those systems already flag road damage from imagery; RoadPilot handles what DOT staff currently do by hand with those detections:
- sort and prioritize detections by importance, with a short justification
- create work orders
- assign them to district crews
- draft public notices or internal emails

RoadPilot does NOT do its own CV detection. Detections are its input.

## Reference mockup
`reference/roadpilot-mockup.html` is the earlier clickable mockup (simulated data, no AI calls). Open it in a browser and use it as the design and workflow spec. Match its look and flow where practical. Its four stages:
1. **Triage**: pull the overnight detection batch, remove duplicates, match against open work orders, score each issue (safety risk /40, road class /25, traffic volume /20, service-level gap /15), and send low-confidence detections to staff review. Staff can approve, or override a priority with a reason.
2. **Work orders**: group approved issues by crew/area; estimate crew size, time on site, equipment, traffic control, cost split (labor/materials/equipment) and best work window; check a monthly budget ($12,000) and hold drafts that would exceed it. On approval the order goes to the AHQ superintendent (or contract administrator for contractor work). RoadPilot never dispatches crews itself.
3. **Repairs**: watch job status, send reminders, escalate overdue jobs to staff.
4. **Verification**: compare follow-up imagery with the original detection; close clear fixes, send unclear ones to staff.
Also: an activity feed that labels each action as Agent or Staff, and a detail drawer explaining why an issue got its score.

In the real version, Claude (via the API) does the reasoning the mockup faked: scoring with justification, reviewing images, drafting work orders and notices. Staff stay in the loop for approvals.

## Data
- Images: real road photos from the RDD2022 dataset, United States subset (Google Street View, 640x640), from the sekilab/RoadDamageDetector GitHub repo. Pascal VOC XML annotations. Damage classes: D00 longitudinal crack, D10 transverse crack, D20 alligator crack, D40 pothole.
- Context: invented but realistic operational fields for Virginia (Charlottesville/Richmond area): road name, route type, GPS, average daily traffic, nearby sensitive sites, days since detected, VDOT district.
- Vary the context so prioritizing detections takes real judgment (e.g., minor damage on a high-traffic road vs. a pothole on a quiet road).
- Credit RDD2022 in the UI/presentation.

## Tech
- Python, Anthropic Python SDK, Streamlit UI.
- Model: `claude-haiku-5-5` during development (cheap); may switch to `claude-sonnet-5-5` for the final demo.
- The agent uses a tool-use loop: Claude decides which tools to call.
- Send detection images to Claude (vision) so it can assess damage itself and cross-check the detector's label.

## API key and budget (important)
- The app's API key lives in `.env` as `ANTHROPIC_API_KEY`, loaded with python-dotenv. Never hard-code it, print it, or commit it. `.env` must be in `.gitignore`.
- The key has a fixed $25 class budget. Keep prompts lean, avoid unnecessary calls, and don't run large loops of API calls without asking.

## Working style
- Build in small, runnable steps; explain how to run each change.
- Keep the demo simple and reliable for a live class presentation.