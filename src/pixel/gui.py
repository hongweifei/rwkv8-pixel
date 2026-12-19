"""tkinter 界面：按描述生成像素画。

生成在后台线程里跑，结果经队列交回主线程刷新，界面不会卡。阶段一权重必填，
阶段二权重可选：缺省时只出粗网格，并提示当前是阶段一输出。同一个权重在多次
生成之间缓存，改参数不会重新载入模型。
"""

from __future__ import annotations

import queue
import threading
import tkinter as tk
import traceback
from pathlib import Path
from tkinter import filedialog, ttk

import numpy as np
import torch
from PIL import Image, ImageTk

from .config import load_config
from .device import resolve_device
from .pipeline import decode_grid, generate, load_bundle
from .sample import Condition, build_prefix, grid_to_rgba, sample_codes
from .sampling import encode_prompt, load_model, pick_tier
from .tiers import TIERS
from .visual import grid_image

LENGTHS = ("64", "128", "256")
ASPECTS = ("1:1", "4:3", "3:4", "2:1", "1:2")
DEVICES = ("auto", "cuda", "cpu", "directml")
TILE = 192
_MODEL_CACHE: dict = {}


class Generator:
    """封装一次生成，供界面在后台线程里调用。"""

    def __init__(self, data_root: str, stage1: str, stage2: str, device: str) -> None:
        self.data_root = data_root
        self.stage1 = stage1
        self.stage2 = stage2
        self.device = device

    def _models(self):
        """按路径与设备缓存已载入的模型，跨多次生成复用。"""
        device = resolve_device(self.device)
        key = (self.stage1, self.stage2, str(device))
        if key not in _MODEL_CACHE:
            stage1_model, layout, meta, _ = load_model(Path(self.stage1), device)
            stage2_model = None
            if self.stage2 and Path(self.stage2).exists():
                stage2_model, _, _, _ = load_model(Path(self.stage2), device)
            _MODEL_CACHE[key] = (stage1_model, stage2_model, layout, meta, device)
        return _MODEL_CACHE[key]

    def run(
        self,
        prompt: str,
        length: int,
        aspect: str,
        num: int,
        temperature: float,
        top_k: int,
        seed: int,
        overlap: bool,
    ) -> tuple[list[np.ndarray], np.ndarray, bool]:
        """生成成图，返回 (网格列表, 调色板, 是否只有阶段一)。"""
        stage1_model, stage2_model, layout, meta, device = self._models()
        vocab, palette, mapper, margin = load_bundle(Path(self.data_root), meta)
        tier = TIERS[pick_tier(length, aspect)]
        words = encode_prompt(prompt, vocab, meta["max_tags"])
        conditions = [Condition(words=words, tier=tier.index) for _ in range(num)]
        tiers = [tier] * num
        if stage2_model is not None:
            images = generate(
                stage1_model,
                stage2_model,
                layout,
                device,
                mapper,
                palette,
                conditions,
                tiers,
                margin,
                seed=seed,
                temperature=temperature,
                top_k=top_k,
                overlap=overlap,
            )
            return images, palette, False

        prefixes = [build_prefix(layout, condition) for condition in conditions]
        width = max(len(item) for item in prefixes)
        batch = np.full((len(prefixes), width), layout.pad, dtype=np.int64)
        for row, item in enumerate(prefixes):
            batch[row, : len(item)] = item

        sequences = sample_codes(
            stage1_model,
            torch.from_numpy(batch).to(device),
            device,
            temperature=temperature,
            top_k=top_k,
            max_tokens=4 * tier.coarse_height * tier.coarse_width,
            use_amp=True,
            generator=torch.Generator().manual_seed(seed),
            height=[tier.coarse_height] * num,
            width=[tier.coarse_width] * num,
        )
        coarse = [
            decode_grid(piece, layout, tier.coarse_height, tier.coarse_width)
            for piece in sequences
        ]
        return coarse, palette, True


class App:
    """界面主体。"""

    def __init__(self, root: tk.Tk, config: dict) -> None:
        self.root = root
        self.root.title("RWKV 像素画生成")
        self.root.geometry("900x820")
        self.queue: queue.Queue = queue.Queue()
        self.rgba: list = []
        self.photos: list = []
        self._busy = False

        data_root = str(config.get("data", "out/local"))
        self.var_data = tk.StringVar(value=data_root)
        self.var_stage1 = tk.StringVar(value=str(Path("out/local/stage1.pt")))
        self.var_stage2 = tk.StringVar(value=str(Path("out/local/stage2.pt")))
        self.var_device = tk.StringVar(value=str(config.get("device", "cpu")))
        self.var_prompt = tk.StringVar(value="1girl long hair blue eyes smile")
        self.var_length = tk.StringVar(value="128")
        self.var_aspect = tk.StringVar(value="1:1")
        self.var_num = tk.IntVar(value=2)
        self.var_temp = tk.DoubleVar(value=0.9)
        self.var_topk = tk.IntVar(value=64)
        self.var_seed = tk.IntVar(value=0)
        self.var_overlap = tk.BooleanVar(value=False)
        self.var_status = tk.StringVar(value="就绪")

        self._build()
        self.root.after(100, self._poll)

    # ---------- 界面 ----------
    def _build(self) -> None:
        pad = {"padx": 6, "pady": 3}
        frame = ttk.Frame(self.root)
        frame.pack(fill="both", expand=True)

        paths = ttk.LabelFrame(frame, text="模型")
        paths.pack(fill="x", **pad)
        for label, variable, row in (
            ("阶段一权重", self.var_stage1, 0),
            ("阶段二权重", self.var_stage2, 1),
            ("数据目录", self.var_data, 2),
        ):
            ttk.Label(paths, text=label, width=10).grid(row=row, column=0, sticky="w", **pad)
            ttk.Entry(paths, textvariable=variable, width=70).grid(row=row, column=1, **pad)
            ttk.Button(paths, text="浏览…", command=lambda v=variable, d=(row == 2): self._browse(v, d)).grid(
                row=row, column=2, **pad
            )
        ttk.Label(paths, text="设备").grid(row=3, column=0, sticky="w", **pad)
        ttk.Combobox(
            paths, textvariable=self.var_device, values=DEVICES, width=10, state="readonly"
        ).grid(row=3, column=1, sticky="w", **pad)

        text = ttk.LabelFrame(frame, text="描述词")
        text.pack(fill="x", **pad)
        ttk.Entry(text, textvariable=self.var_prompt, width=100).pack(fill="x", **pad)

        options = ttk.LabelFrame(frame, text="参数")
        options.pack(fill="x", **pad)
        row = ttk.Frame(options)
        row.pack(fill="x", **pad)
        ttk.Label(row, text="长边").pack(side="left")
        ttk.Combobox(row, textvariable=self.var_length, values=LENGTHS, width=6, state="readonly").pack(
            side="left", **pad
        )
        ttk.Label(row, text="宽高比").pack(side="left")
        ttk.Combobox(row, textvariable=self.var_aspect, values=ASPECTS, width=6, state="readonly").pack(
            side="left", **pad
        )
        ttk.Label(row, text="张数").pack(side="left")
        ttk.Spinbox(row, from_=1, to=8, textvariable=self.var_num, width=4).pack(side="left", **pad)
        ttk.Label(row, text="温度").pack(side="left")
        ttk.Spinbox(row, from_=0.1, to=1.5, increment=0.1, textvariable=self.var_temp, width=4).pack(
            side="left", **pad
        )
        ttk.Label(row, text="top-k").pack(side="left")
        ttk.Spinbox(row, from_=1, to=256, increment=1, textvariable=self.var_topk, width=5).pack(
            side="left", **pad
        )
        ttk.Label(row, text="种子").pack(side="left")
        ttk.Spinbox(row, from_=0, to=99999, increment=1, textvariable=self.var_seed, width=6).pack(
            side="left", **pad
        )
        ttk.Checkbutton(row, text="重叠平均", variable=self.var_overlap).pack(side="left", **pad)

        controls = ttk.Frame(frame)
        controls.pack(fill="x", **pad)
        self.button = ttk.Button(controls, text="生成", command=self._generate)
        self.button.pack(side="left", **pad)
        ttk.Button(controls, text="保存成图…", command=self._save).pack(side="left", **pad)
        ttk.Label(controls, textvariable=self.var_status).pack(side="left", **pad)

        self.gallery = ttk.Frame(frame)
        self.gallery.pack(fill="both", expand=True, **pad)

    def _browse(self, variable: tk.StringVar, directory: bool) -> None:
        if directory:
            choice = filedialog.askdirectory()
        else:
            choice = filedialog.askopenfilename(filetypes=[("PyTorch 检查点", "*.pt"), ("全部", "*.*")])
        if choice:
            variable.set(choice)

    # ---------- 生成 ----------
    def _generate(self) -> None:
        if getattr(self, "_busy", False):
            return
        # tkinter 变量只能在主线程里读，后台线程读会抛异常；这里一次取完
        params = {
            "prompt": self.var_prompt.get(),
            "length": int(self.var_length.get()),
            "aspect": self.var_aspect.get(),
            "num": int(self.var_num.get()),
            "temperature": float(self.var_temp.get()),
            "top_k": int(self.var_topk.get()),
            "seed": int(self.var_seed.get()),
            "overlap": bool(self.var_overlap.get()),
        }
        paths = {
            "data_root": self.var_data.get(),
            "stage1": self.var_stage1.get(),
            "stage2": self.var_stage2.get(),
            "device": self.var_device.get(),
        }
        self._busy = True
        self.button.state(["disabled"])
        self.var_status.set("生成中…")
        threading.Thread(target=self._worker, args=(paths, params), daemon=True).start()

    def _worker(self, paths: dict, params: dict) -> None:
        try:
            generator = Generator(**paths)
            images, palette, coarse_only = generator.run(**params)
            self.queue.put(("ok", (images, palette, coarse_only, paths["device"])))
        except Exception:  # noqa: BLE001
            self.queue.put(("error", traceback.format_exc()))


    def _poll(self) -> None:
        try:
            kind, payload = self.queue.get_nowait()
        except queue.Empty:
            self.root.after(100, self._poll)
            return

        self._busy = False
        self.button.state(["!disabled"])
        if kind == "error":
            self.var_status.set("生成失败")
            top = tk.Toplevel(self.root)
            top.title("错误")
            area = tk.Text(top, width=100, height=20)
            area.pack(fill="both", expand=True)
            area.insert("end", str(payload))
        else:
            images, palette, coarse_only, device = payload
            self._show(images, palette)
            note = "阶段一粗网格（未找到阶段二权重）" if coarse_only else "两阶段成图"
            self.var_status.set(f"完成：{len(images)} 张，{note}，设备 {device}")
        self.root.after(100, self._poll)

    def _show(self, images: list[np.ndarray], palette: np.ndarray) -> None:
        for widget in self.gallery.winfo_children():
            widget.destroy()
        self.photos = []
        self.rgba = []
        for index, grid in enumerate(images):
            scale = max(1, TILE // min(grid.shape))
            rgba = grid_to_rgba(grid, palette, scale=scale)
            self.rgba.append(rgba)
            photo = ImageTk.PhotoImage(Image.fromarray(rgba))
            self.photos.append(photo)
            row, column = divmod(index, 4)
            label = tk.Label(self.gallery, image=photo)
            label.grid(row=row, column=column, padx=4, pady=4)

    def _save(self) -> None:
        if not self.rgba:
            self.var_status.set("还没有可保存的图")
            return
        path = filedialog.asksaveasfilename(
            defaultextension=".png", filetypes=[("PNG", "*.png")]
        )
        if not path:
            return
        grid_image(self.rgba, Path(path), columns=min(4, len(self.rgba)))
        self.var_status.set(f"已保存到 {path}")


def main(config_path: str | Path) -> None:
    config = load_config(Path(config_path))
    root = tk.Tk()
    App(root, config)
    root.mainloop()


if __name__ == "__main__":
    main(Path("configs/local-sample.yaml"))
