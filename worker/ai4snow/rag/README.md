# 本地教学检索

在 worker/ai4snow 中运行。教材和本机索引不随仓库分发。[接口与示例](schemas/v1/README.md)

## 启用

在已配置聊天模型的环境下运行 `./run_agent_rag.sh`，通过原来的聊天页面提问。启动脚本仅对本次进程开启 RAG。原入口 `./run_agent_local.sh` 默认关闭，保留已有配置。两种启用方式都会把选中的教材片段、问题和教学背景传给配置的模型服务。只需本机查资料时，直接使用下面的检索服务，不用模型密钥。

单独启动本机检索服务，在另一个终端启动 Agent。

```sh
.venv-agent/bin/python -m uvicorn rag.api:app --host 127.0.0.1 --port 8767
# 另一个终端
AI4SNOW_RAG_MODE=http ./run_agent_rag.sh
```

检查服务，或直接试查资料。

```sh
curl --noproxy '*' http://127.0.0.1:8767/health
curl --noproxy '*' -H 'Content-Type: application/json' \
  -d '{"query":"落叶飘换方向总停","system":"CASI","k":3}' http://127.0.0.1:8767/retrieve
curl --noproxy '*' -H 'Content-Type: application/json' \
  -d '{"query":"二级短弯考什么","system":"JSBA"}' http://127.0.0.1:8767/retrieve
curl --noproxy '*' -H 'Content-Type: application/json' \
  -d '{"query":"团展刻滑和引申刻滑有什么区别","system":"JSBA"}' http://127.0.0.1:8767/retrieve
```

- `system` 可选 auto、CASI、JSBA。明确提到两套体系时分开检索，每套最多 k 条。双板、视频测量类请求跳过。
- `mode` 默认为 bm25，可传 hybrid。聊天端用 `AI4SNOW_RAG_SEARCH=hybrid` 切换。关键词检索包含中英文术语扩展、标题与章节权重和去重。混合模式将其与本机中英文句向量的余弦相似度排名融合。向量不可用时回退到关键词检索。
- JSBA 技术问题检索《技术滑行手册》中文节选。可问“JSBA 站位和站姿有什么区别”“JSBA 第24页”或“JSBA PDF 第11页”。书页与 PDF 页分别定位。中文节选覆盖书页 6–29、34–35、94–123，书页 25 只有图示，未建立正文索引。不能用它回答 2025 新版特有内容。
- 带级别或考核意图的问题单独匹配 12 条 [Badge Test 官方考级要求](https://www.jsba.or.jp/education/badgetest/)。检索结果的 `kind` 区分教材 manual 与考级表 badge。普通技术词建议写明体系，未指定时默认 CASI，团展、压力刻滑等专门术语可自动匹配 JSBA。
- 使用聊天端时只在教练路径检索，模型返回所用片段 ID，程序核对并显示来源。编号合法不保证每句话均有原文支持。来源记录在响应 trace 中，不写入视频事实。指定体系缺资料时停止该次教材问答，一般教学无结果时保留原有提示。未修改 CV、评分和视频对比流程。

## 重新建库

`rag/chunk.py` 按 PDF 页面、文本块和分栏提示切分，并处理 JSBA 表格跨行级别。`rag/build.py` 和 `rag/index.py` 验证内容后原子替换 JSON 索引，记录来源哈希。原文、索引和本地可执行文件留在本机。使用前确认教材的使用、外发和分发范围。

新机器上将两份 CASI PDF 和 `JSBA技术滑行手册.pdf` 放在 `ref/`，CASI 文件名分别匹配 `CASI中文教材*.pdf` 和 `CASI英文教材*.pdf`。`rag/manual.py` 只对已核验哈希的 29 页中文节选应用书页映射，换版须重新核对。首次建库没有该 PDF 时只建立 CASI 与考级表，已有 JSBA 手册的索引在 PDF 遗失时会拒绝覆盖。以下命令用于首次准备。复现同一版数据时保留原有 jsba.html，跳过下载。

```sh
mkdir -p .agent_runtime/rag
python3 -m venv .agent_runtime/rag/build-env
.agent_runtime/rag/build-env/bin/python -m pip install -r requirements-rag-build.txt
curl -fsSL https://www.jsba.or.jp/education/badgetest/ -o .agent_runtime/rag/jsba.html
.agent_runtime/rag/build-env/bin/python -m rag.build --lexical-only
```

可选的向量模式依赖 macOS、Swift 和本机可用的中英文 NaturalLanguage 模型。独立建库环境与原有 Agent 环境分开。

```sh
swiftc -O rag/embedding.swift -o .agent_runtime/rag/embed
.agent_runtime/rag/build-env/bin/python -m rag.build
.agent_runtime/rag/build-env/bin/python -m rag.check_build --dense
```

`rag.check_build` 在临时目录重建并逐条比对数据，模拟下载到无效网页时的更新。纯关键词版去掉 `--dense`。本次机器已在系统 python3 安装建库依赖，可直接使用 `python3 -m rag.check_build --dense`。

## 离线回归

运行 `./rag/regression.sh`。脚本在 `.agent_runtime/rag_checks/` 下新建独立目录，依次执行关闭与开启测试、检索对照、口语诊断、本机 HTTP 集成和既有 Phase 4、5 评估。HTTP 集成测试会临时占用 8767 端口，完成后关闭测试进程。聊天模型使用固定模拟输出。Phase 5 是合成对照实验，口语诊断单独记录，不计入基础门槛。
