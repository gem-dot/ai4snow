# AI4Snow · Local review application

[Recorded demo](https://github.com/gem-dot/ai4snow-demo) · [Project overview](../../README.md)

## Installation

Use separate environments for the vision worker and chat service. The commands assume a Unix shell, Python 3.11 for vision and Python 3.14 for the agent.

```sh
python3.11 -m venv .venv-cv
.venv-cv/bin/python -m pip install -r requirements.txt
python3.14 -m venv .venv-agent
.venv-agent/bin/python -m pip install -r requirements-agent.txt
cp -n .env.agent.example .env.agent
```

Set AI4SNOW_CV_PYTHON to the absolute worker interpreter path. Configure DEEPSEEK_API_KEY locally for model responses. Supply authorized weights at `model/checkpoints/yolo/yolov8x.pt` and `model/rtmlib_cache/hub/checkpoints/rtmpose-x_simcc-body7_pt-body7_700e-384x288-71d7b7e9_20230629.onnx`.

## Quick start

```sh
.venv-agent/bin/python -m unittest discover -s tests
./run_agent_local.sh
```

Open http://127.0.0.1:8766/ and request a review of an authorized clip. To run vision separately, replace the input path with a local file.

```sh
.venv-cv/bin/python run_ski_pipeline.py input/clip.mp4 --name demo --output-root output --python "$PWD/.venv-cv/bin/python" --profile
```

## Repository structure

| Path | Purpose |
| --- | --- |
| agent/ | Graph, FastAPI, browser UI, evidence checks, SQLite |
| rag/ | Local retrieval, indexing and schema checks |
| evaluators/ | Pipeline routing and timing analysis |
| video_keypoint_tracker.py | Detection, association, pose and rendering |
| tests/ | Agent and retrieval regression cases |
| stage2A through stage3B | Pose lifting and motion reconstruction |


## Research tests and external assets

Use the CV environment with pytest to run python tests/run_research.py. The avatar contract suite expects stage3A/output/test1/avatar_motion.npz and stage3B/output/test1/avatar_motion.npz from authorized local runs. The research pipelines also use external MotionBERT and MotionAGFormer assets. The separate avatar environment can be selected with the preview launcher's --python option.

The agent suite skips retrieval integration tests when the local teaching index is absent. See [retrieval setup](rag/README.md). Keep the service bound to loopback. Model-backed coaching sends questions, selected text and structured evidence to the configured provider. Only use material authorized for that provider.
