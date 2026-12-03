"""Generate the full-parameter SFT report from a run's saved metrics and logs."""

import argparse
import json
import re
from html import escape
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt


METRICS = ("Recall@5", "Recall@10", "Recall@20", "NDCG@5", "NDCG@10", "NDCG@20", "mrr")
STEP_LOG = re.compile(r"step=(\d+)/\d+ loss=(\S+) lr=(\S+)")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def label(name):
    return name.upper() if name in ("mrr", "ndcg") else name.replace("_", " ").title()


def save_figure(fig, path):
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_training(run, figures, history, best_epoch):
    epochs = [row["epoch"] for row in history]
    steps = [row["step"] for row in history]
    step_log = STEP_LOG.findall((run / "run.log").read_text(encoding="utf-8"))
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.7), constrained_layout=True)
    axes[0].plot(epochs, [row["train_loss"] for row in history], "o-", label="Train")
    axes[0].plot(epochs, [row["valid_loss"] for row in history], "o-", label="Validation")
    axes[0].axvline(best_epoch, color="0.5", linestyle="--", label="Selected epoch")
    axes[0].set(title="Token cross-entropy", xlabel="Epoch", xticks=epochs)
    axes[0].legend(fontsize=8)
    if step_log:
        logged_steps, logged_loss, logged_lr = zip(*step_log)
        logged_steps = [int(value) for value in logged_steps]
        axes[1].plot(logged_steps, [float(value) for value in logged_loss], ".-", markersize=2)
        axes[2].plot(logged_steps, [float(value) for value in logged_lr], ".-", markersize=2)
    for axis, title in zip(axes[1:], ("Logged training loss", "Learning rate")):
        axis.axvline(steps[epochs.index(best_epoch)], color="0.5", linestyle="--")
        axis.set(title=title, xlabel="Optimizer step")
    axes[2].ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    save_figure(fig, figures / "training.png")

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.7), constrained_layout=True)
    axes[0].bar(epochs, [row["train_seconds"] for row in history], label="Train")
    axes[1].bar(epochs, [row["validation_seconds"] for row in history], color="tab:orange")
    axes[0].set(title="Training time", ylabel="Seconds", xlabel="Epoch", xticks=epochs)
    axes[1].set(title="Validation time", ylabel="Seconds", xlabel="Epoch", xticks=epochs)
    save_figure(fig, figures / "runtime.png")


def plot_validation(figures, history, best_epoch):
    epochs = [row["epoch"] for row in history]
    domains = history[0]["validation_ranking"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.9), constrained_layout=True)
    for axis, metric in zip(axes, ("Recall@10", "NDCG@10", "mrr")):
        for domain in domains:
            values = [row["validation_ranking"][domain][metric] for row in history]
            style = {"color": "black", "linewidth": 2.3} if domain == "macro" else {}
            axis.plot(epochs, values, "o-", label=label(domain), **style)
        axis.axvline(best_epoch, color="0.5", linestyle="--")
        axis.set(title=metric.upper() if metric == "mrr" else metric, xlabel="Epoch", xticks=epochs)
        axis.set_ylim(bottom=0)
    axes[0].legend(fontsize=8)
    save_figure(fig, figures / "validation_ranking.png")


def plot_test(figures, domains):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.0), constrained_layout=True)
    cutoffs = (5, 10, 20)
    for axis, metric in zip(axes, ("Recall", "NDCG")):
        for domain, scores in domains.items():
            style = {"color": "black", "linewidth": 2.3} if domain == "macro" else {}
            axis.plot(cutoffs, [scores[f"{metric}@{k}"] for k in cutoffs], "o-", label=label(domain), **style)
        axis.set(title=metric, xlabel="K", xticks=cutoffs)
        axis.set_ylim(bottom=0)
    axes[0].legend(fontsize=8)
    names = [label(domain) for domain in domains]
    mrr = [scores["mrr"] for scores in domains.values()]
    bars = axes[2].barh(names, mrr)
    axes[2].bar_label(bars, fmt="%.4f", padding=4)
    axes[2].set_xlim(0, max(0.002, 1.25 * max(mrr)))
    axes[2].set(title="MRR", xlabel="Score")
    axes[2].invert_yaxis()
    save_figure(fig, figures / "test_ranking.png")


def table(headers, rows):
    head = "".join(f"<th>{escape(str(value))}</th>" for value in headers)
    body = "".join(
        "<tr>" + "".join(f"<td>{escape(str(value))}</td>" for value in row) + "</tr>" for row in rows
    )
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def write_report(run, best, alignment, history, test, max_test_users):
    args = best["arguments"]
    best_epoch = best["training_history"][-1]["epoch"]
    alignment_epoch = alignment["training_history"][-1]
    validation_rows = [
        (row["epoch"], row["step"], f"{row['train_loss']:.5f}", f"{row['valid_loss']:.5f}",
         f"{row['valid_recall_at_10']:.5f}", f"{row['valid_ndcg_at_10']:.5f}", f"{row['valid_mrr']:.5f}")
        for row in history
    ]
    test_rows = [
        (label(domain), scores.get("users", "—"), *(f"{scores[metric]:.5f}" for metric in METRICS))
        for domain, scores in test.items()
    ]
    valid_users = "、".join(
        f"{label(domain)} {scores['users']:,}"
        for domain, scores in history[-1]["validation_ranking"].items() if domain != "macro"
    )
    test_scope = f"各域最多 {max_test_users:,} 位用户" if max_test_users else "完整测试集"
    path = run / "sft_report.html"
    path.write_text(f"""<!doctype html>
<html lang="zh-CN"><meta charset="UTF-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Gemma 全参数推荐 SFT</title>
<style>
body {{ max-width: 1200px; margin: 2rem auto; padding: 0 1rem; font: 16px/1.6 system-ui, sans-serif; color: #19232d; }}
h2 {{ margin-top: 2rem; }} img {{ display: block; width: 100%; }} code {{ overflow-wrap: anywhere; }}
table {{ border-collapse: collapse; display: block; overflow-x: auto; }}
th, td {{ padding: .35rem .8rem; border-bottom: 1px solid #d9e2e8; white-space: nowrap; text-align: right; }}
th:first-child, td:first-child {{ text-align: left; }}
</style>
<h1>Gemma 全参数推荐 SFT</h1>
<p>初始权重 <code>{escape(best['alignment_checkpoint'])}</code>，第 {alignment_epoch['epoch']} 轮，
alignment 验证损失 {alignment_epoch['valid_loss']:.6f}。</p>
<p>可训练参数 {best['trainable_parameters']['trainable']:,}，峰值学习率 {args['learning_rate']:.3g}，
全局 batch {best['effective_global_batch_size']}，训练 {len(history)} 轮。</p>
<p>选中的权重为第 {best_epoch} 轮，按验证集宏平均 Recall@10 选取，并依次用 NDCG@10 和损失打破平局。</p>
<h2>训练曲线</h2>
<img src="figures/training.png" alt="逐轮训练与验证损失、逐步训练损失和学习率">
<img src="figures/runtime.png" alt="每轮训练和验证耗时">
<h2>验证集排名</h2>
<p>各轮使用固定验证用户。{escape(valid_users)}。</p>
<img src="figures/validation_ranking.png" alt="各域验证集 Recall@10、NDCG@10 和 MRR">
{table(("Epoch", "Step", "Train loss", "Valid loss", "Recall@10", "NDCG@10", "MRR"), validation_rows)}
<h2>测试集排名</h2>
<p>使用选中的权重评估{test_scope}。Macro 为各域等权平均。</p>
<img src="figures/test_ranking.png" alt="各域测试集 Recall、NDCG 和 MRR">
{table(("Domain", "Users", *METRICS[:-1], "MRR"), test_rows)}
<p><a href="training_results.json">逐轮原始指标</a> · <a href="evaluation/metrics.json">测试原始指标</a> ·
<a href="run.log">运行日志</a></p>
</html>
""", encoding="utf-8")
    print(f"SFT report: {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    run = parser.parse_args().run_dir
    history = read_json(run / "training_results.json")["history"]
    best = read_json(run / "best" / "adapter_config.json")
    best_epoch = best["training_history"][-1]["epoch"]
    alignment = read_json(run / "alignment_config.json")
    evaluation = read_json(run / "evaluation" / "metrics.json")
    result = evaluation["results"]["full_sft"]
    test = {name: metrics for name, metrics in result.items() if name != "parameters"}
    figures = run / "figures"
    figures.mkdir(exist_ok=True)
    plt.rcParams.update({"axes.grid": True, "grid.alpha": 0.25, "axes.axisbelow": True})
    plot_training(run, figures, history, best_epoch)
    plot_validation(figures, history, best_epoch)
    plot_test(figures, test)
    write_report(run, best, alignment, history, test, evaluation["max_users_per_domain"])


if __name__ == "__main__":
    main()
