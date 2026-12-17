![AI4Snow · Turn Lab. A frame-by-frame timing study.](cover.svg)

# AI4Snow · 逐弯回放

**教练说“这里慢了”，能不能点回那一帧？** 这个独立演示把一句观察拆成两个可定位的峰值、一个时间差和一条可验证的下一趟练习。换成遮挡片段，同一套逻辑会拒绝判断。

**[在线体验（私有）](https://ai4snow-turn-lab.gemdot.chatgpt.site)** · [离线页面入口](dist/index.html) · [分析逻辑](dist/analysis.js) · [验证用例](test/replay.test.js)

> 该仓库是独立的合成数据演示，不是 AI4Snow 的完整应用或实测性能报告。它演示结构化轨迹下游的证据定位与规则问答。没有真实训练视频、模型权重、原始项目历史或在线服务。

## 30 秒上手

下载仓库并解压，直接用浏览器打开 **`dist/index.html`**。无构建、无账号、无网络依赖。也可以在仓库根目录运行以下命令，然后访问 `http://localhost:8080`：

```sh
python3 -m http.server 8080 --bind 127.0.0.1 --directory dist
```

1. 在默认的**第 2 弯**，打开「骨架」。点击「板心峰」和「髋部峰」分别回到 6.00 s 和 6.32 s。拖动曲线，画面和时间码同步。
2. 试问「和第 1 弯比呢？」或「下一趟练什么？」。对话重用当前弯的缓存结果，不重新分析。
3. 切到**第 4 弯**。观察曲线缺口，再点「能看出受力吗？」。这里的好结果是拒绝误判，而不是给出一个貌似精确的数字。
4. 选择「本弯数据」导出 JSON。帧号、时间戳、坐标和判断结果都可独立核对。

## 可重复实验

| 弯 | 时间窗口（左闭右开） | 板心峰帧 | 髋部峰帧 | 髋部相对时差 |
|---|---:|---:|---:|---:|
| 1 | 0–4 s | 50 | 48 | −80 ms |
| 2 | 4–8 s | 150 | 158 | +320 ms |
| 3 | 8–12 s | 250 | 250 | 0 ms |
| 4 | 12–16 s | — | — | 拒绝判断：25 帧缺失 |

**度量。** 在稳定的示意画面中，以参考线为零记录板心横坐标 `b`，记录髋部横坐标 `h`。蓝线为 `|b| / 108`，橙线为 `|h − b| / 54`，分母是绘图尺度。时差是两条曲线各自唯一峰值所在的采样时间之差（髋部减板心）。只比较时序，不对两者的高度做物理解释。

**拒绝条件。** 每段固定 100 帧、帧号从零起。时钟不递增或帧序有误时抛出错误；置信度低于 0.8、观测缺失、极差低于 0.05、峰值重复或靠近边缘时不输出时差。阈值只用于示例，不是经临床或教练标定的标准。

**为什么不用总分？** 一早一晚可能在平均值中抵消。峰值时间对应也不代表姿态正确。平面轨迹不测量足底压力、实际刃角或滑雪水平，单次窗口不能用来证明进步。真实视频还要处理运动相机、视角、遮挡、裁切及可变帧率。

## 实现和检查

- [analysis.js](dist/analysis.js)：确定性逐帧样本、双峰提取、时钟校验、证据门槛。
- [visual.js](dist/visual.js)：按同一份样本绘制关节、雪板、轨迹与原创山景。姿态为风格化示意，不是物理仿真。
- [app.js](dist/app.js)：整段或单弯回放、逐帧前后、三档速度、问答路由与 JSON 导出。
- [replay.test.js](test/replay.test.js)：时间差、振幅对照、坏数据、遮挡和渲染的回归测试。

在 Node.js 20+ 中运行，无需安装依赖：

```sh
node --test test/replay.test.js
node cover.js  # 从代码重新生成仓库封面
```

导出数据后，可用同一分析函数核对结果：

```sh
node -e "const a=require('./dist/analysis.js'),s=require('./AI4Snow-synthetic-turn-2.json'); console.log(a.evaluate(s.rows).ms)"
# 320
```

## 和完整项目的关系

原项目设计将通用教学和视频分析分开。视频分析需要明确意图；视觉模块完成检测、跟踪和姿态提取，专业分析模块汇总证据，教练据此提出建议并核验。**这里仅实现独立的合成轨迹、回放及本地问答**，不复现原系统的视觉压力代理公式，也不演示真实检测、数据库、模型推理或训练。接入新的观测源时，需要重新定义和验证数据契约，不能把示意坐标直接当成检测器输出。

---

**English** · A standalone, dependency-free snowboard replay demo. Select a turn, inspect both time-linked peaks and compare them with another turn. The last example intentionally withholds a timing estimate when evidence is missing. All motion is synthetic; no foot pressure, edge angle, skill score or real model performance is inferred.
