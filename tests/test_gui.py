"""界面模块的测试。

只检查模块可导入与常量清单，不创建窗口：无显示环境里 Tk 初始化会失败。
"""

from __future__ import annotations


def test_gui_module_imports() -> None:
    from pixel import gui

    assert gui.LENGTHS == ("64", "128", "256")
    assert gui.DEVICES[0] == "auto"
    assert gui.ASPECTS[0] == "1:1"


def test_gui_generator_accepts_paths() -> None:
    from pixel.gui import Generator

    generator = Generator("out/local", "out/local/stage1.pt", "out/local/stage2.pt", "cpu")
    assert generator.data_root == "out/local"
