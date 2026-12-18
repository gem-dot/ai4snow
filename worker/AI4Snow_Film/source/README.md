# AI4Snow 竖屏宣传片

主剪辑为 `AI4Snow_Chat_RAG.mp4`，共 525 帧。备用剪辑为 `AI4Snow_Sport_10s.mp4`，共 500 帧。两版均为 1080 × 1920、50 fps、H.264，无音轨。封面为 `AI4Snow_Cover.jpg`。

## 主版配乐落点

| 时间（秒） | 动作 |
|---|---|
| 0.00 | 滑行近景，换刃怎么更顺 |
| 1.42 | 第一次点击发送 |
| 2.00 | 教练慢放，骨架追踪 |
| 3.30 | 追问 CASI 换刃方法 |
| 4.00 | 教材分块与向量化 |
| 6.40 | 展开架构 |
| 8.00 | 回到对话，显示换刃顺序与出处 |
| 9.70 | 品牌落版 |
| 10.50 | 结束 |

## 素材与数据

实拍取自 `ai4snow/input/test2.MP4`。姿态关键点取自 `ai4snow/stage2A/output/test2/foundation/pose_sequence.pt`，按源帧索引插值并做轻度平滑。界面、对话、标志与架构动画为宣传片设计，处理过程按节奏压缩。教材分块和向量化在建库时进行，粒子球为示意。片中板刃示意图表达教学概念，未测量真实板刃角。

核对项目本机索引后，CASI 中文 500 条、英文 677 条和 JSBA 手册 55 条合计 1,232 个向量化片段。另有 12 条考级记录。混合检索“CASI 怎么讲换刃？”首条为 `casi-zh-2019-85-0`，对应中文《参考指南》书页 79，PDF 第 85 页。片中回答为概括。对外发布前请确认实拍素材可用于宣传。

## 本机重渲染

在本目录用 zsh 运行。需要原项目文件、snowboard 环境、Chrome 与 Node.js。渲染会覆盖同名导出文件。

```sh
export FF="$HOME/miniconda3/envs/snowboard/lib/python3.11/site-packages/imageio_ffmpeg/binaries/ffmpeg-macos-aarch64-v9.0"
"$HOME/miniconda3/envs/snowboard/bin/python" prepare.py
CUT=chat node render.mjs
node render.mjs
node render.mjs -1
cp /tmp/a4snow-cut/p-1.jpg ../AI4Snow_Cover.jpg
```

`chat.js` 控制主版，`film.js` 包含通用绘制、架构分层和运动版时间线。传入整数帧号可只导出预览，例如 `CUT=chat node render.mjs 140 303 360 470`。
