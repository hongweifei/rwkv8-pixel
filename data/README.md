# 数据目录

这个目录整体不进仓库，脚本从公开渠道重新下载。下面是每种数据怎么取。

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

## Danbooru2026 元数据

用来统计标签与分级，图像本体不在本项目使用范围内（见 `docs/data-and-resolution.md`）。

```powershell
mkdir data/danbooru
cd data/danbooru
curl.exe -L -C - --retry 5 -o posts-snapshot.parquet `
  "https://www.modelscope.cn/datasets/mirror013/danbooru2026/resolve/master/metadata/posts-snapshot.parquet"
```

3.81 GiB。国内走 ModelScope 约 4 MB/s，走 `hf-mirror.com` 只有 0.28 MB/s，差一个量级。

## 整理后的缓存

`data/encoded` 由 `prepare` 生成，不必手动准备：

```powershell
uv run pixel prepare --source "amber=data/amber" --output data/encoded
```
