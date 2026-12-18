# AI4Snow · Private engineering repository

[Recorded demos and architecture](https://github.com/gem-dot/ai4snow-demo) · [Interactive replay](https://gem-dot.github.io/snow.html) · [Run locally](worker/ai4snow/README.md)

The current application lives in **worker/ai4snow**. It runs a local browser interface and starts video analysis when requested. The original detector, tracker, pose estimator and timing algorithms are preserved.

## Structure

| Area | Entry point |
| --- | --- |
| Browser, FastAPI and LangGraph | [agent](worker/ai4snow/agent) |
| Detection and tracking | [video_keypoint_tracker.py](worker/ai4snow/video_keypoint_tracker.py) |
| End-to-end vision | [run_ski_pipeline.py](worker/ai4snow/run_ski_pipeline.py) |
| Timing and evaluation | [evaluators](worker/ai4snow/evaluators) |
| Teaching materials | [RAG setup](worker/ai4snow/rag/README.md) |
| Research | foundation, stage2A/B, stage3A/B, motion_selection, avatar, ski_motion and world_action_model under worker/ai4snow |
| Regression | [tests](worker/ai4snow/tests) |
| Earlier service | client, server, admin, docker-compose.yml and worker/ai4snow/worker.py |

## Earlier web service

The local agent runs independently of the earlier React, Express, Prisma and Redis service. To work on that service, run npm ci separately in each of client, server and admin. Copy server/.env.example to server/.env. Set distinct random secrets locally. The legacy Python worker requires the same INTERNAL_API_KEY. The seed and admin tools require the corresponding email and password settings in the shell. Run npm run db:push from the repository root against a fresh local database. Start each service using the root dev:server, dev:client and dev:admin scripts. The optional Redis container binds to loopback. This archive does not include live deployment configuration.

## Verification

The local release check passed 117 agent tests with the private teaching index and 93 tests across nine research suites with two local test motions. The original 517-frame replay is documented in the public demo repository. Read the local-run guide for required external assets.

Keep this branch private. Do not upload keys, raw videos, databases, trace exports, manuals, third-party weights or session records. No redistribution license is granted.

## Video production utilities

[Editing tools](worker/AI4Snow_Film/source/README.md) and [a second camera sequence](worker/AI4Snow_Film/IMG_1788/source/README.md) are stored separately from the application. These are promotional compositions. The public demo repository uses pipeline output and browser recordings. Source footage, pose exports and rendered promotional cuts stay local.
