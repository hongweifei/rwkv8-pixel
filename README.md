# rwkv8-pixel

基于 RWKV-8 的像素画文本到图像模型，可在单张消费级显卡上从零训练。

## 定位

像素画由少量精确颜色和大片同色区域构成，决定观感的是像素的对齐、留存与描边。本项目把像素画当作离散网格直接建模，输入描述，输出像素图。

数据来自动漫插画：把 576 像素长边的插画降到 256 网格，得到该尺寸下应有的细节量。实测像素化结果相对原图的保真度为 23.1 至 28.4 dB，接近无损。

## 表示

**逐行游程编码**。一行内连续的同色像素压成一个（颜色，长度）对，一行的长度误差不会推移后续所有行的相位，每行以 ROW_END 收尾重新对齐。

**全局调色板**。3,584 个按频次选取的精确色，接一段每通道 3 位的均匀格共 512 色，合计 4,096 色。均匀格给未命中精确段的颜色一个误差上界：单通道不超过 16，三维不超过 27.7。按数据集的实际用色统计，这套配比的重建平均误差为 0.63，同规模全取频次色则是 4.68。调色板不参与训练，重建误差只来自覆盖度。

**两阶段生成**。整图自回归在 256 网格上单图近两万 token，训练与推理都不可行。改为先出粗网格整图，再逐块细化：

```mermaid
graph LR
    A[描述词 + 档位] --> B[阶段一：粗网格整图]
    B --> C[粗图]
    A --> D[阶段二：逐块细化]
    C --> D
    D --> E[细网格成图]
```

阶段二以粗图上对应区域为条件，把细块细化到细网格。块与块并行，粗图已把全局结构传给每一块。

**十五个档位**。粗网格边长取 16、32、64，各配五种比例。一张插画按三档各产出一条样本，因此每个分辨率都有数据：缩小是真正的降采样，得到的是该尺寸应有的细节量。

| 粗网格 | 细网格 | 比例 |
| --- | --- | --- |
| 16 | 64 | 1:1、4:3、3:4、2:1、1:2 |
| 32 | 128 | 同上 |
| 64 | 256 | 同上 |

块边长取细网格长边的八分之一，沿长边恒为八块。实测插画在 256 网格下，块边长 64 时每块三到五千 token，32 时七百到一千四，而全图 token 总量恒定在四万六千到七万三千之间。

## 序列形态

阶段一：

```text
[BOS, 档位, 描述词…, SEP, IMG_START,
 (颜色, 长度)…, ROW_END, … 共 H 行, IMG_END, EOS]
```

阶段二：

```text
[BOS, 档位, 描述词…, SEP, COARSE_START, 粗图码…, COARSE_END,
 IMG_START, 细块码…, IMG_END, EOS]
```

损失只从最后一个 IMG_START 起算，条件段与粗图段一律屏蔽。档位标记同时承载分辨率与宽高比，解码端据此确定网格尺寸。

## 约束解码

逐 token 生成网格时，行宽与行数由档位完全确定；让模型自行决定这两项，早期偏差会累积成错位的画面。生成时把格式写成状态机：行宽强制取档位值，游程长度按该行剩余像素收窄，铺满后只允许 ROW_END，行数达到档位高度后只允许 IMG_END。

实测行数相对误差从 1.84 降到 0.00，行宽命中率从 0.561 升到 1.000。

各阶段的可选集固定不变，预先叠成一张表，逐步只做一次按行查表。八张图的生成耗时从 13.82 秒降到 5.37 秒，每张 0.67 秒；约束相对不约束的开销占比从 72% 降到 28%。

阶段二还可以按块限制候选色，把每块的选色收在它粗图颜色附近。实测细像素与所在粗格颜色的距离中位为 2.8，随机取两色为 157.4。

逐块生成时各块的均值色会各自漂移，相邻块差出三四十就成了错位的拼图。实测在完全正确的训练条件下，生成块的均值色与它自己粗图条件相差 24.7，而真实块只差 6.7。该约束能把漂移压到 12.7，代价是把块内颜色推向允许集的浅端、画面整体变白，因此默认不启用。

## 结构

```text
src/pixel/
  tokens.py              词表布局：颜色、长度、行尾、结构标记、档位、词
  runs.py                逐行游程编解码
  palette.py             全局调色板与查表映射
  convert.py             插画像素化
  tiers.py               十五档分辨率与选档
  twostage.py            两阶段样本构建与块切分
  sample.py              采样原语：前缀、掩码、解码
  sampling.py            按描述生成、编码无损性校验
  train_ar.py            训练循环
  visual.py              拼版与写出
  data/prepare.py        多数据源整理，产出两阶段序列
  data/dataset.py        数据集与按 token 预算出批
  rwkv8/wkv7_chunked.py  WKV-7 广义 delta 规则的分块并行计算
  rwkv8/block.py         主干单块
  rwkv8/model.py         自回归模型与增量推理
  rwkv8/rosa.py          在线后缀自动机
```

主干沿用 RWKV-8 结构：RWKV-7 时间混合加通道混合，叠加按 token 索引的 DeepEmbed 调制与 ROSA 后缀自动机特征。

## 安装

```bash
uv sync --extra cuda    # NVIDIA
uv sync --extra rocm    # AMD（Linux 或受支持的 Windows 显卡）
uv sync --extra directml  # Windows 上的 AMD 核显，走 Direct3D 12
uv sync --extra cpu     # 仅 CPU
```

## 整理数据

```bash
uv run pixel prepare --source "illustration=data/illustration" --output data/two-stage-100k-4096 --limit 100000 --stage-two-blocks 6
```

数据下载方式见 [data/README.md](data/README.md)。`illustration`、`amber`、`danbooru` 是内置预设，也可写成 `名字=目录:通配` 自定义。

产物是调色板、词表与两套序列，分别放在 `stage1/` 与 `stage2/` 下。一份清单里一张图产出三条阶段一样本与数十条阶段二样本。

## 训练

```bash
uv run pixel train --config configs/stage1-5090.yaml --stage 1
uv run pixel train --config configs/stage2-5090.yaml --stage 2
```

`configs/stage1-5090.yaml` 面向 RTX 5090：12 层 512 维、一亿一千二百万参数，词表八千二百四十九。两份配置都关闭 `torch.compile`：同批次出现十余种形状，编译后每步 32.4 秒，未编译只要 1.44 秒。

块内并行的时间步长取 256。实测每步 1.05 秒、26.8k token 每秒，块长 128 时为 1.44 秒、19.5k，块长 64 时为 1.88 秒、15.0k，峰值显存都是 13.3 GiB。

出批按 token 预算而非样本数：每批约三万两千 token，短样本给大批、长样本给小批。实测序列一千时批四为 14.0k tok/s、批三十二为 36.6k，固定样本数会让短样本吃不满算力。补齐到 128 的整数倍，浪费控制在 1.04 至 1.12 倍。

训练关闭梯度检查点会显存不足，因此保持开启。

每轮末用验证集生成预览，写到 `out/stage1/stage1-epochNNN.png`。

## 采样

```bash
uv run pixel sample --config configs/stage1-5090.yaml \
  --checkpoint out/stage1/best.pt \
  --prompt "1girl long hair blue eyes smile" \
  --length 256 --aspect 3:4 --num 8
```

`--length` 取 64、128 或 256，`--aspect` 取 `1:1`、`4:3`、`3:4`、`2:1` 或 `1:2`。阶段一生成粗网格整图。

完整的两阶段生成用 `imagine`：

```bash
uv run pixel imagine \
  --stage1 out/stage1/best.pt --stage2 out/stage2/best.pt \
  --config configs/local-sample.yaml \
  --prompt "1girl long hair blue eyes smile" --length 256 --aspect 3:4 --num 4
```

阶段二默认单起点一次拼成；`--overlap` 开启后按两个起点各拼一张、在 RGB 空间取平均，耗时翻倍。设备按可用性自动选择：CUDA、ROCm、XPU、MPS、DirectML 与 CPU 走同一条路径，DirectML 用于 Windows 上的 AMD 核显。

训练检查点带优化器状态，体积是权重的三倍。导出推理包用 scripts/export_checkpoint.py。

编码无损性可以逐样本校验：

```bash
uv run pixel reconstruct --config configs/stage1-5090.yaml --count 8
```

## 界面

```bash
uv run pixel gui --config configs/local-sample.yaml
```

图形界面里可以改权重路径、描述词与采样参数，生成在后台线程进行，结果直接显示并可以保存成图。找不到阶段二权重时会在状态栏说明并按阶段一粗网格输出。

## 测量

`scripts/` 下是各项取值的实测依据，都在 5090 上跑过：

| 脚本 | 测什么 |
| --- | --- |
| `bench_convert.py` | 像素化的保真度与耗时 |
| `bench_convert_colors.py` | 像素化的色数设置 |
| `bench_palette_capacity.py` | 调色板容量与最近邻距离 |
| `diag_palette_size.py` | 调色板规模与重建误差 |
| `bench_block_real.py` | 真实语料下的块边长与序列长度 |
| `bench_block_length.py` | 块边长与每块 token 数 |
| `bench_sequence.py` | 长序列的吞吐与显存 |
| `bench_config.py` | 编译开关、梯度检查点、分块长度对吞吐的影响 |
| `bench_grammar.py` | 按阶段查表的掩码构造开销 |
| `bench_sample.py` | 生成耗时在模型前向与约束解码上的分布 |
| `check_data_quality.py` | 各档位样本分布与三形态对照 |
| `verify_data_chain.py` | 从原图重算像素化结果，与已保存的 token 逐像素比对 |
| `diag_accuracy.py` | 教师强制下按 token 类别的准确率 |
| `diag_coarse_error.py` | 阶段一粗图与真值的色距 |
| `diag_generation.py` | 自由生成的尺寸与结构偏差 |
| `diag_prompt.py` | 同一档位下多提示词的生成对照 |
| `predict_coarse.py` | 用阶段一权重产出粗图预测，供阶段二按不完美条件训练 |
| `preview_stage1.py` | 从权重生成阶段一预览 |
| `preview_stage2.py` | 两阶段整图对照：原图、生成粗图、细化结果 |

## 测试

```bash
uv run pytest -q
```

覆盖 WKV 分块与串行的数值一致、增量推理对齐整段前向、游程编解码往返、后缀自动机与暴力实现对照、两阶段序列形态与块拼合、按 token 预算出批与补齐掩码、像素化保真度、档位展开与选档。
