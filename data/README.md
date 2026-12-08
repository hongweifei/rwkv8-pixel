# 数据目录

这个目录整体不进仓库，脚本从公开渠道重新下载。下面是每种数据怎么取。

## 动漫插画

训练的主要来源。Danbooru 的三十一万余张插画，长边统一 576 像素，附标签。
图像以文件形式存放在 `images/` 下，清单 `tags.jsonl` 逐行记录 `post_id`、
标签与尺寸。

```text
data/illustration/
  tags.jsonl
  images/
    1000.jpg
    2000.jpg
    …
```

整理时按档位把每张图缩到 64、128、256 三个分辨率，各自产出阶段一与阶段二的样本。

## AMBER Pixel64

102,489 张 64×64 RGBA 像素画，CC0 或公有领域，来自 GitHub。仓库只放 parquet，
直接用 curl 取：

```powershell
mkdir data/amber
cd data/amber
$base = "https://ghfast.top/https://raw.githubusercontent.com/DylanMartinLSC/amber-pixel64/main/data"
foreach ($f in @(
  "train-00000-of-00005.parquet", "train-00001-of-00005.parquet",
  "train-00002-of-00005.parquet", "train-00003-of-00005.parquet",
  "train-00004-of-00005.parquet", "validation-00000-of-00001.parquet",
  "test_ood-00000-of-00001.parquet")) {
  curl.exe -L -C - --retry 5 -o $f "$base/$f"
}
```

`raw.githubusercontent.com` 直连会超时，上面用了 `ghfast.top` 前缀。合计约 91 MB。

源图原生 64×64，只能支撑 64 档，放进 128 与 256 档会得到插值噪点。

## Danbooru2026 元数据

用来统计 `pixel_art` 标签的规模与分布。图像按 `post_id % 1000` 分布在一千个 tar 分片里，
合计 3.4 TB，因此这份元数据只用于评估，不作为训练数据来源。

```powershell
mkdir data/danbooru
cd data/danbooru
curl.exe -L -C - --retry 5 -o posts-snapshot.parquet `
  "https://www.modelscope.cn/datasets/mirror013/danbooru2026/resolve/master/metadata/posts-snapshot.parquet"
```

3.81 GiB。国内走 ModelScope 约 4 MB/s，走 `hf-mirror.com` 只有 0.28 MB/s。

## 整理后的缓存

`data/two-stage` 由 `prepare` 生成，不必手动准备：

```powershell
uv run pixel prepare --source "illustration=data/illustration" --output data/two-stage
```

产物包含调色板、词表与两阶段序列：

```text
data/two-stage/
  palette.npy
  vocab.json
  meta.json
  stage1/  tokens.npy  offsets.npy
  stage2/  tokens.npy  offsets.npy
```
