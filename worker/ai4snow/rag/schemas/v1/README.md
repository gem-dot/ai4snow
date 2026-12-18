# RAG V1 数据契约

[检索服务与本机建库](../../README.md)

这组 JSON Schema 使用 Draft 2020-12，描述当前构建器、检索 API 和教练模块之间的数据。用于离线验证和接入开发，线上仍使用现有 Pydantic 入参和程序校验。示例正文为占位内容，示例索引使用全零哈希，不能充当生产索引或真实教学证据。

| 数据对象 | Schema | 示例 | 生产者 → 消费者 |
|---|---|---|---|
| 磁盘索引 | [index](index.schema.json) | [最小词项索引](examples/index.json) | 构建器 → 索引加载器 |
| 索引片段 | [chunk](chunk.schema.json) | [带 vector 的片段](examples/chunk.json) | 切分与向量化 → 索引 |
| 检索命中 | [hit](hit.schema.json) | [不含向量的片段](examples/hit.json) | 排序器 → 教练模块或 API 客户端 |
| 健康检查 | [health](health.schema.json) | [服务状态](examples/health.json) | GET /health → 调用方 |
| 检索请求 | [retrieve_request](retrieve_request.schema.json) | [查询手册](examples/retrieve_request.json) | 调用方 → POST /retrieve |
| 检索成功响应 | [retrieve_response](retrieve_response.schema.json) | [手册](examples/retrieve_response.json) · [考级](examples/retrieve_response.badge.json) · [缺页](examples/retrieve_response.missing.json) · [范围拦截](examples/retrieve_response.blocked.json) | POST /retrieve → 调用方 |
| 模型内部回答 | [model_answer](model_answer.schema.json) | [回答及所用 ID](examples/model_answer.json) | 聊天模型 → grounded |
| 单条追踪事件 | [rag_trace](rag_trace.schema.json) | [有效引用](examples/rag_trace.json) | 教练节点 → 聊天响应的 trace 数组 |

## 1. 片段、索引与健康状态

- `id` 在当前索引内唯一。CASI 如 `casi-zh-2019-80-0`，末两段为 PDF 页与页内序号。JSBA 技术手册如 `jsba-manual-zh-24`，末段为书页。考级如 `jsba-badge-2-0`，末两段为级别与项目序号。跨版比较时一并核对来源哈希。
- `system` 区分 CASI、JSBA，`kind` 区分 manual、badge，`lang` 为 zh、en、ja。展示信息取自 `edition`、`source`、`section`、`title` 和 `text`。标题可为空。
- `pdf_page` 与 `printed` 均从 1 计数。CASI 缺少可靠书页时允许 `printed: null`。JSBA 手册两者都必填。手册的 `grade` 为 null。考级的两种页码均为 null，`grade` 为 1–5，来源为官方 URL。
- 磁盘 `chunk` 必须带 `vector`，仅词项索引及考级记录用空数组。返回的 `hit` 禁止携带向量。维度属于编码器版本，当前快照中文 640、英文 512。
- `index.schema` 固定为 1。`sources` 将输入文件名映射到 SHA-256，`encoder` 为编码器文件哈希或 null。`counts` 按语言计数，`collections` 按体系与类型计数。
- 索引的 `dense` 是非空向量条数。健康响应中的同名字段是布尔值，反映编码器文件是否存在且哈希匹配。判断某次查询是否使用向量，应读取返回的 `mode`。

## 2. 检索 HTTP 接口

`POST /retrieve` 接受 JSON。客户端应先去掉查询首尾空白，使用下列类型并避免额外字段。

| 字段 | 取值 | 默认 |
|---|---|---|
| query | 非空字符串，1–3000 字符 | 必填 |
| system | auto、CASI、JSBA | auto |
| k | 整数 1–5，每个体系独立计算 | 3 |
| mode | bm25、hybrid | bm25 |
| level | unknown、beginner、intermediate、advanced | unknown |
| discipline | unknown、snowboard、alpine_ski | unknown |

可直接提交[请求示例](examples/retrieve_request.json)。按本轮数据，查询 JSBA 倾倒与反弓，传入 `k=1`，命中 `jsba-manual-zh-24`。同一段资料可用“JSBA 第24页”或“JSBA PDF 第11页”定位。

- **正常响应**有 `hits`、`mode` 和 `missing`。未命中的体系列入 `missing`，双体系可能只命中一套。合计最多 10 条。默认自动识别，未识别体系的普通教学问题走 CASI。
- **实际模式**有 bm25、hybrid、bm25_fallback、page、badge、no_match。双体系按 CASI、JSBA 顺序以加号拼接，例如 `bm25+no_match`。按页查找未命中仍可能为 page。
- **范围与冲突**返回 HTTP 200，`mode` 为 out_of_scope 或 conflict，`hits` 为空，不带 `missing`。客户端应先判断模式。
- **接口错误**包括入参不合法的 422 和索引无法加载的 503。错误体的 `detail` 不适用成功响应 Schema。Agent 连接超时或解析失败等情况会在内部记为 unavailable。

## 3. 引用与追踪

模型返回 `answer` 和 `ids`。ID 需从当前命中中选择，按约定去重。证据不足可返回空数组，程序会停止展示该结论。正文不手写页码、网址或来源编号。程序核对本轮候选及所涉体系，再从片段生成可展示的引用。Schema 只能检查形状，不能判断语义是否受原文支持。

`coach_model_response` 中的 `retrieved_ids` 表示候选，`sources` 仅含实际采纳的 ID 和展示标签。明确要求的体系缺证据时，事件为 `rag_no_evidence`，附带 `mode`。模型内部对象与单条 RAG 事件分别校验，两者都不描述完整的 `/api/agent/chat` 响应。

## 4. 离线校验与维护

在 AI4Snow 根目录执行。主解释器需要 `jsonschema>=4.18,<5` 和 `referencing`，项目内 `.venv-agent/bin/python` 需具备 Agent 依赖。准备本机输入、完整 V1 索引和测试代码。校验器通过进程内 TestClient 和模拟模型运行，无需启动常驻服务或配置真实模型密钥。

```sh
python3 -m rag.check_schemas
```

校验器检查 Schema 本身、示例与反例、全索引记录、ID 唯一性、语言与集合计数、向量数、文件哈希、Pydantic 字段一致性、检索结果及引用事件。成功时输出 JSON 汇总，失败时返回非零退出码。该命令针对已收录中文手册的 V1 快照。复测实际检索排名请另跑 `./rag/regression.sh`。

每个文件的 `$id` 使用保留域名 `ai4snow.invalid` 标识版本。将同目录下所有 `*.schema.json` 以各自 `$id` 注册到本地 Registry，按相对 `$ref` 解析，完全离线。严格契约拒绝多余字段，并要求模型 ID 互异。运行时对部分输入有类型转换或去重行为，调用端应遵循契约。修改字段时同步更新示例与反例，破坏兼容性的变更建议另建版本目录。
