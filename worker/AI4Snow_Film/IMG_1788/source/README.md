# AI4Snow · IMG_1788 制作说明

`AI4Snow_1788.mp4` 为 11.50 秒宣传版。音乐可对齐 1.35 秒第一次发送、3.01 秒追问、3.68 秒动作特写、5.08 秒 JSBA 手册入库、6.64 秒架构展开、7.90 秒回复、10.64 秒片尾。另附 14 秒教练复盘版 `IMG_1788_Coach.mp4` 和宣传封面。两条视频都是 9:16、1080 × 1920、50 fps、无音轨。

## 镜头与标注

唯一实拍来源为 Downloads 下的 IMG_1788.MOV。第一次侧视选段约 5.12–6.24 秒，观察屈膝和髋部位置。第二次选段以 14.60–15.84 秒为主，观察肩线、手套接近雪面和出弯起身。片尾另用约 13.7–14.4 秒画面。时间标注为换算到 50 fps 后的原片时间，部分片段按变速和定格处理。

使用本机 YOLOv8x 每 5 帧定位一次人物，插值检测框后逐帧运行 RTMPose-X。两段共 430 帧姿态数据，做了短窗口平滑。肩线由两肩关键点连成，手套圈由手腕点加画面偏移定位，膝部圆弧为示意。画面能呈现二维投影，单个机位无法据此测量受力、真实立刃角或判断反弓程度。计时、交互与教练文案为宣传剪辑设计，片中回复经过人工概括。

## JSBA 依据

本机 JSBA《技术滑行手册》中文节选索引含 55 个有正文的书页。动画中的粒子云示意向量化，检索时直接使用已建索引。片中入库示例为第 12、24、27 页。

- 以“JSBA 倾倒和反弓怎么配合？”进行本地混合检索，首条命中 jsba-manual-zh-24。书页 24（PDF 第 11 页）讨论身体向弯心倾倒与反弓调节上身位置。让双手自然离雪并观察回正情况是针对本片的练习提示。
- 以“JSBA 髋膝踝 屈伸 联动”检索，首条命中 jsba-manual-zh-27。书页 27（PDF 第 12 页）讨论髋、膝、踝在屈伸中的配合。

## 重渲染

在本目录运行。需要原片、Node、Chrome 和本机 snowboard 环境。已附关键点文件 pose.json，无需再次运行模型。重渲染会覆盖此版同名成片。

```sh
export A4WORK=/tmp/ai4snow-1788/master
export FF="$HOME/miniconda3/envs/snowboard/lib/python3.11/site-packages/imageio_ffmpeg/binaries/ffmpeg-macos-aarch64-v9.0"
export PY="$HOME/miniconda3/envs/snowboard/bin/python"
zsh extract.sh
node render.mjs -1
cp "$A4WORK/p-1.jpg" ../AI4Snow_1788_Cover.jpg
node render.mjs
CUT=review node render.mjs
"$PY" verify.py
```

如需重新提取姿态，在 extract.sh 之后运行 `"$PY" -B pose.py` 与 `"$PY" check.py`，检查临时目录中的关键点预览，再使用新的 pose.json。不要将本片的姿态文件直接套在其他视频上。
