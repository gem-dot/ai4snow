# AI4Snow · 对话式滑雪视频教练

上传一段滑雪视频，在聊天里提问、定位候选弯段并回放。FastAPI 提供本机页面，视觉分析生成姿态和转弯指标，教练模块根据结构化证据与可选教材检索结果回答。

[安装与启动](worker/ai4snow/README.md) · [教材检索](worker/ai4snow/rag/README.md) · [离线测试](worker/ai4snow/tests)

## 开发

唯一维护仓库为 `gem-dot/ai4snow`。从 `main` 新建功能分支，提交前检查文件范围并运行离线回归。视频、教材、数据库、模型权重与密钥保留在本机。

```sh
cd worker/ai4snow
.venv-agent/bin/python -B -m unittest discover -s tests
node --check agent/web/static/chat.js
```

## 历史版本

| 分支 | 内容 |
| --- | --- |
| [archive/turn-lab](https://github.com/gem-dot/ai4snow/tree/archive/turn-lab) | 原 main 的交互演示 |
| [archive/full-project](https://github.com/gem-dot/ai4snow/tree/archive/full-project) | 精简前的完整工程，含旧前端、WAM 与 Stage 实验 |

原 `portfolio-2026-12` 分支保留用于既有链接。查看旧项目请使用单独的检出目录，避免覆盖本机运行数据。
