# AI4Snow · 本机滑雪视频复盘

本机运行 2D 姿态分析与视频回放，DeepSeek 可选。建议使用 Apple Silicon Mac。浏览器选择一个 MP4 / MOV（上限 1 GiB），输入问题并发送。只选择文件不会启动推理。视觉曲线不能测量足底压力或评定滑雪能力。

## 启动

在此目录运行。已有环境直接执行最后一行。

```sh
python3 -m venv .venv-agent
.venv-agent/bin/python -m pip install -r requirements-agent.txt
cp -n .env.agent.example .env.agent
# 在 .env.agent 中指定 AI4SNOW_CV_PYTHON 和可选的 DEEPSEEK_API_KEY
./run_agent_local.sh
```

打开 [本地页面](http://127.0.0.1:8766/)。只绑定本机，未提供公网账户认证。视频保存在本机，联网讲解会将问题、必要历史、教学上下文与结构化证据发给配置的模型服务。请勿提交密钥、媒体、运行数据库和真实对话记录。

## 视觉环境与可选教材

CV 使用独立 Python 3.11 环境，Agent 在 Python 3.14 下验证。将 CV 解释器绝对路径写入本地 `.env.agent` 的 `AI4SNOW_CV_PYTHON`。

```sh
python3.11 -m venv .venv-cv
.venv-cv/bin/python -m pip install -r requirements.txt
mkdir -p input model/checkpoints/yolo model/rtmlib_cache/hub/checkpoints
```

在本机准备有权使用的检测与姿态权重。默认路径如下。

- `model/checkpoints/yolo/yolov8x.pt`
- `model/rtmlib_cache/hub/checkpoints/rtmpose-x_simcc-body7_pt-body7_700e-384x288-71d7b7e9_20230629.onnx`

ByteTrack 配置随源码提供。可选的 Real-ESRGAN 使用 `model/checkpoints/realesrgan/RealESRGAN_x2plus.pth`。模型文件、视频与教材均不在 Git 中。启用教材检索前，按 [RAG 说明](rag/README.md) 准备本机索引后运行 `./run_agent_rag.sh`。选中的教材片段会随问题发给配置的模型服务。

## 目录导航

| 路径 | 用途 |
|---|---|
| agent/web、agent/api.py | 聊天、上传与 HTTP 接口 |
| agent/graph.py、agents.py、coaching.py | 状态图、意图与教学 |
| agent/harness.py、evidence.py、motion_report.py | 工具权限、可核验事实、候选事件 |
| agent/store.py、cv_jobs.py、cv_watchdog.py | SQLite 任务和消息、后台执行与监护 |
| run_ski_pipeline.py、video_keypoint_tracker.py、evaluators/ | 实际调用的 2D 分析链 |
| tests/、middle_test/verify_exports.py | 离线回归与可选的本机追踪 |
| input、output、model、.agent_runtime | 本机数据、结果、权重和运行状态 |

## 回归与诊断

```sh
.venv-agent/bin/python -m unittest discover -s tests
.venv-agent/bin/python -m agent.phase4_eval
.venv-agent/bin/python -m agent.phase5_ablation
```

以上为本地离线评测。

服务启动后访问 [健康检查](http://127.0.0.1:8766/health)。离线测试使用模拟模型，缺少本机教材索引时部分集成用例会跳过。
