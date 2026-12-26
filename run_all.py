"""一键运行全部实验：打印结果、保存日志，并把真实控制台输出渲染成运行截图。"""
from __future__ import annotations

import contextlib
import io
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import exp1_iris, exp2_life, exp3_explore, exp4_coverage  # noqa: E402
from src.plotting import terminal_shot  # noqa: E402

RESULT_DIR = ROOT / "results"


class _Tee(io.TextIOBase):
    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for stream in self.streams:
            stream.write(s)
        return len(s)

    def flush(self):
        for stream in self.streams:
            stream.flush()


def _run(fn, real_stdout):
    buf = io.StringIO()
    with contextlib.redirect_stdout(_Tee(real_stdout, buf)):
        fn()
    return buf.getvalue()


def _excerpt(text, stop_after):
    """截取到包含 stop_after 的那一行为止，用于生成报告里用的运行截图。"""
    lines = text.rstrip("\n").split("\n")
    for i, line in enumerate(lines):
        if stop_after in line:
            return "\n".join(lines[: i + 1]) + "\n"
    return text


def main():
    RESULT_DIR.mkdir(exist_ok=True)
    real_stdout = sys.stdout
    real_stdout.write("$ python run_all.py\n\n")
    real_stdout.flush()

    text1 = _run(exp1_iris.main, real_stdout)
    text2 = _run(exp2_life.main, real_stdout)
    real_stdout.write("\n")
    text3 = _run(exp3_explore.main, real_stdout)
    real_stdout.write("\n")
    text4 = _run(exp4_coverage.main, real_stdout)

    full_log = "$ python run_all.py\n\n" + text1 + "\n" + text2 + "\n" + text3 + "\n" + text4
    (RESULT_DIR / "run_log.txt").write_text(full_log, encoding="utf-8")

    # 完整输出（存入仓库展示）
    terminal_shot(text1.rstrip() + "\n", str(RESULT_DIR / "00_console_exp1.png"),
                  window_title="python run_all.py  —  exp1_iris")
    terminal_shot(text2.rstrip() + "\n", str(RESULT_DIR / "00_console_exp2.png"),
                  window_title="python run_all.py  —  exp2_life")

    # 报告用运行截图：截取到核心结果（准确率/CV）为止，尺寸适配 A4 版心
    shot1 = "$ python run_all.py\n\n" + _excerpt(text1, "平均准确率")
    shot2 = "$ python run_all.py\n\n" + _excerpt(text2, "平均准确率")
    terminal_shot(shot1, str(RESULT_DIR / "01_screenshot_exp1.png"),
                  window_title="python run_all.py  —  exp1_iris",
                  cols=92, fontsize=8.4, width_in=7.2)
    terminal_shot(shot2, str(RESULT_DIR / "02_screenshot_exp2.png"),
                  window_title="python run_all.py  —  exp2_life",
                  cols=92, fontsize=8.4, width_in=7.2)

    real_stdout.write("\n全部实验完成，结果已保存到 results/ 目录。\n")


if __name__ == "__main__":
    main()
