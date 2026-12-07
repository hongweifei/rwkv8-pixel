# rwkv8-pixel

基于 RWKV-8 的像素画文本到图像模型，可在单张消费级显卡上从零训练。

## 定位

像素画由少量精确颜色和大片同色区域构成，一张精灵图平均只有 6 种颜色，决定观感的是像素的对齐、留存与描边纪律。本项目把像素画当作离散网格直接建模。

数据表示取**逐行游程编码**：一行内连续的同色像素压成一个（颜色，长度）对，64×64 的图从 4096 个 token 降到中位 956 个，重建无损。颜色走**全局调色板**：1,024 个最高频精确色加一段 4 bit 均匀格，合计 5,120 色；精确段命中即无损，均匀段覆盖低频色。

分辨率按**原生像素网格**分三档（16/32/64）。AMBER 里 72.5% 的精灵原生尺寸不超过 32 像素，统一按 64 画布训练时七成样本的大部分 token 都在说「这里是透明的」。分档后平均序列长度从 1,095 降到 684 token（AMBER 全量 99,742 张）。

主干沿用 RWKV-8 结构：RWKV-7 时间混合加通道混合，叠加按 token 索引的 DeepEmbed 调制与 ROSA 后缀自动机特征。

## 结构

```text
src/pixel/
  tokens.py              词表布局：颜色、长度、行尾、结构标记、档位、词
  runs.py                逐行游程编解码
  palette.py             全局调色板与像素映射
  tiers.py               原生像素倍率检测与分档
  sample.py              采样原语：前缀、掩码、解码
  sampling.py            按描述生成、编码无损性校验
  train_ar.py            训练循环
  data/prepare.py        多数据源整理，按档位分组
  data/dataset.py        数据集与长度分桶出批
  rwkv8/wkv7_chunked.py  WKV-7 广义 delta 规则的分块并行计算
  rwkv8/block.py         主干单块
  rwkv8/model.py         自回归模型与增量推理
  rwkv8/rosa.py          在线后缀自动机
```

序列形态：

```text
[BOS, 档位, 描述词…, SEP, IMG_START,
 (颜色, 长度)…, ROW_END, (颜色, 长度)…, ROW_END, … 共 H 行,
 IMG_END, EOS]
```

整图展平编码时，一行的长度误差会推移后续所有行的相位；按行编码让每行以 ROW_END 收尾，模型每行都能重新对齐。条件段不计损失，损失覆盖图像码、行尾、IMG_END 与 EOS。

条件段由描述词与档位组成，内容与尺度都由描述词表达。

## 安装

```bash
uv sync --extra cuda    # NVIDIA
uv sync --extra rocm    # AMD
uv sync --extra cpu     # 仅 CPU
```

## 整理数据

```bash
uv run pixel prepare --source "amber=data/amber" --output data/encoded
```

数据下载方式见 [data/README.md](data/README.md)。多数据源可重复 `--source`，`amber` 与 `danbooru` 是内置预设，也可写成 `名字=目录:通配` 自定义。

整理产物按档位分组排列（先 16 档、再 32、最后 64），训练时直接按区间取用。

## 训练

```bash
uv run pixel train --config configs/ar.yaml
uv run pixel resume --config configs/ar.yaml --checkpoint out/ar/last.pt --epochs 4
```

每轮末会用训练集的几条描述生成图像，写到 `out/ar/sample-epochNNN.png`。

`configs/ar.yaml` 的规模（8 层 256 维、10.5M 参数）以一块 4 CU 的 AMD 核显为基准，实测约 4.7k token/s。`configs/ar-5090.yaml` 面向 RTX 5090：12 层 512 维、119M 参数，开启 `torch.compile` 后实测 52k token/s。

## 采样

```bash
uv run pixel sample --checkpoint out/ar/best.pt \
  --prompt "pixel art, creature, small green slime" \
  --grid 32 --num 8
```

`--grid` 取 16、32 或 64，决定输出网格边长。

## 测试

```bash
uv run pytest -q
```

覆盖 WKV 分块与串行的数值一致、增量推理对齐整段前向、游程编解码往返、后缀自动机与暴力实现对照、档位检测与居中放大、分桶出批与补齐掩码。
