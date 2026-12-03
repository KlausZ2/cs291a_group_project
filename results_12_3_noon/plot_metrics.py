"""Plot the joint soft-label run from its logged measurements."""
import argparse
import json
import re
import time
from pathlib import Path
from tempfile import NamedTemporaryFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator, PercentFormatter


ROOT = Path(__file__).resolve().parent
STEP = re.compile(
    r"^step=(\d+)/(\d+) local_mean_loss=([\d.eE+-]+) grad_norm=([\d.eE+-]+) "
    r"elapsed=([\d.]+)s peak_GiB=([\d.]+)$"
)
INK, TEAL, BLUE = "#203544", "#087d75", "#365c94"


def save_figure(fig, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Readers may open a figure while the trainer is writing its next log entry.
    with NamedTemporaryFile(dir=destination.parent, suffix=".png", delete=False) as tmp:
        pending = Path(tmp.name)
    try:
        fig.savefig(pending, dpi=160, facecolor="white")
        pending.replace(destination)
    finally:
        plt.close(fig)
        pending.unlink(missing_ok=True)


def read_steps(log):
    rows = []
    for line in log.read_text().splitlines():
        if line.startswith("Launching "):
            rows.clear()  # run.log is appended to on retries
        match = STEP.fullmatch(line)
        if match:
            rows.append(tuple(map(float, match.groups())))
    return np.asarray(rows)


def plot_training(run, rows, config, metrics):
    step, total, loss, norm, elapsed, memory = rows.T
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.9), sharex=True)
    fig.subplots_adjust(left=.09, right=.97, bottom=.10, top=.81, hspace=.41, wspace=.23)
    fig.text(.06, .946, "三域软标签续训", size=22, weight="bold", color=INK)
    fig.text(.06, .89, f"α = {config['arguments']['alpha']:g}     ｜     "
             f"更新步 {int(step[-1]):,} / {int(total[-1]):,}     ｜     "
             f"训练耗时 {elapsed[-1] / 60:.1f} 分钟", size=11, color="#495e6a")
    loss_ax, norm_ax, time_ax, memory_ax = axes.flat
    loss_ax.plot(step, loss, color=TEAL, label="rank 0 累计加权均值")
    if metrics:
        loss_ax.scatter(metrics["steps"], metrics["train_loss"], color="#be682e",
                        marker="D", s=35, label="全卡整轮均值", zorder=4)
    loss_ax.legend(frameon=False, fontsize=9)
    norm_ax.plot(step, norm, color=BLUE, lw=1.4)
    norm_ax.axhline(1., color="#a06e4e", ls="--", lw=1, label="梯度裁剪阈值 1.0")
    norm_ax.legend(frameon=False, fontsize=9)
    # Elapsed time includes setup on the first step. Use intervals between observations.
    time_ax.plot(step[1:], np.diff(elapsed) / np.diff(step), color=BLUE, lw=1.4)
    memory_ax.step(step, memory, where="post", color=TEAL)
    memory_ax.set_ylim(0, max(memory) * 1.16)
    for ax, title in zip(axes.flat, ("训练损失（加权交叉熵）", "梯度范数（裁剪前）",
                                     "两次记录间的平均训练耗时（秒 / 步）", "rank 0 峰值显存（GiB）")):
        ax.set_title(title, loc="left", fontsize=12, color=INK)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.grid(axis="y", color="#dce3e6", linewidth=.7)
        ax.set_axisbelow(True)
    for ax in axes[-1]:
        ax.set_xlabel("续训更新步")
    save_figure(fig, run / "figures/training.png")


def plot_ranking(run, domains, splits):
    names = [name.replace("_", " ") for name in domains] + ["三域宏平均"]
    y = np.arange(len(names))
    fig, axes = plt.subplots(1, 3, figsize=(12.3, 4.6), sharey=True)
    fig.subplots_adjust(left=.16, right=.95, bottom=.11, top=.77, wspace=.25)
    fig.text(.04, .90, "三域推荐排名指标", fontsize=21, weight="bold", color=INK)
    for ax, key in zip(axes, ("Recall@10", "NDCG@10", "mrr")):
        height = .60 / len(splits)
        for i, (label, scores) in enumerate(splits):
            values = [scores[d][key] for d in [*domains, "macro"]]
            offset = (i - (len(splits) - 1) / 2) * height
            bars = ax.barh(y + offset, values, height=height, label=label, color=(TEAL, BLUE)[i])
            ax.bar_label(bars, labels=[f"{v:.2%}" for v in values], fontsize=8, padding=3)
        ax.set_title(key if key != "mrr" else "MRR", loc="left", color=INK)
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.set_xlim(0, ax.dataLim.xmax * 1.33 or .01)
        ax.grid(axis="x", color="#dce3e6", linewidth=.7)
        ax.set_axisbelow(True)
    axes[0].set_yticks(y, labels=names)
    axes[0].invert_yaxis()
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper right",
               bbox_to_anchor=(.97, .97), ncol=len(splits), frameon=False)
    save_figure(fig, run / "figures/ranking.png")


def draw(root=ROOT):
    run = root / "full_train_soft"
    config = json.loads((run / "config.json").read_text())
    metrics_file = run / "metrics.json"
    metrics = json.loads(metrics_file.read_text()) if metrics_file.exists() else None
    rows = read_steps(run / "run.log")
    with plt.rc_context({"font.family": ["Noto Sans CJK JP", "DejaVu Sans"],
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.spines.left": False, "axes.edgecolor": "#b5c1c7",
                         "xtick.color": "#4e616d", "ytick.color": "#4e616d"}):
        if rows.size:
            plot_training(run, rows, config, metrics)
        if metrics:
            splits = [("验证集", metrics["validation_by_domain"])]
            test = root / "evaluation_soft/metrics.json"
            if test.is_file():
                splits.append(("测试集", json.loads(test.read_text())["results"]["soft_sft"]))
            plot_ranking(run, config["arguments"]["domains"], splits)
    return bool(rows.size and rows[-1, 0] == rows[-1, 1])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--follow", action="store_true", help="Refresh the training figure every minute through the last update")
    follow = parser.parse_args().follow
    while True:
        done = draw()
        if done or not follow:
            break
        time.sleep(60)
