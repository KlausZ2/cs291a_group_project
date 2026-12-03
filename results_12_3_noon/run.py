"""Select alpha on three-domain validation, train one joint model, then evaluate held-out users."""
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from onerec.catalog import DOMAINS
from .prepare import ROOT, dump

PARENT = Path("resluts_12_3/full_sft_20261203T104406Z_TzTb9a/best").resolve()
ALPHAS = [0.0, 0.10, 0.20, 0.30]
ORDER = ["macro Recall@10", "macro NDCG@10", "smaller alpha"]
PYTHON = sys.executable


def run(args, cards, folder):
    folder.mkdir(exist_ok=True, parents=True)
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ",".join(map(str, cards)),
           "PYTHONUNBUFFERED": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
           "OPENBLAS_NUM_THREADS": "1", "TOKENIZERS_PARALLELISM": "false"}
    command = [PYTHON, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={len(cards)}", *args]
    with (folder / "run.log").open("a") as log:
        print("Launching", command, "on GPUs", env["CUDA_VISIBLE_DEVICES"], file=log, flush=True)
        subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)


def train_command(out, alpha):
    return ["-m", "results_12_3_noon.train", "--checkpoint", str(PARENT), "--output", str(out),
            "--domains", *DOMAINS, "--alpha", str(alpha), "--micro", "48", "--valid-limit", "2048"]


def trial(pair):
    i, alpha = pair
    out = ROOT / "pilots" / f"alpha_{alpha:.2f}"
    if not (out / "metrics.json").is_file():
        run([*train_command(out, alpha), "--train-limit", "4096"], [2*i, 2*i+1], out)
    return json.loads((out / "metrics.json").read_text())


def main():
    if not PARENT.is_dir():
        raise FileNotFoundError(PARENT)
    stats = [json.loads((ROOT / "data" / d / "summary.json").read_text()) for d in DOMAINS]
    dump(ROOT / "experiment.json", dict(parent=str(PARENT), domains=DOMAINS, alphas=ALPHAS,
         selection_order=ORDER, pilot_train_per_domain=4096, pilot_valid_per_domain=2048, seed=42,
         full_train=sum(s["train_prefixes"] for s in stats), full_epochs=1, lr=2e-5, global_batch=192,
         full_train_gpus=[2, 3], formal_candidates="positive alpha only",
         full_train_output="full_train_soft", per_gpu_batch=48, accumulation_steps=2,
         alpha_definition="total substitute probability mass on the SID loss; observed keywords retain unit weight",
         candidate_rule="At most two same-domain, same-leaf products with title TF-IDF cosine >= 0.08",
         context_rule="From the last 20 items take up to five sharing a leaf with the target. "
                      "Two observations of a matching brand, explicit Beauty scent, or explicit Sports/Toys color "
                      "give candidates one 3x multiplier if the attribute distinguishes them; then normalize.",
         no_candidate="100% observed product", ranking="domain-constrained SID beam search, beam width 20"))
    with ThreadPoolExecutor(max_workers=len(ALPHAS)) as pool:
        trials = list(pool.map(trial, enumerate(ALPHAS)))
    best = max((t for t in trials if t["alpha"] > 0), key=lambda t: (t["validation"]["Recall@10"], t["validation"]["NDCG@10"], -t["alpha"]))
    overall = max(trials, key=lambda t: (t["validation"]["Recall@10"], t["validation"]["NDCG@10"], -t["alpha"]))
    dump(ROOT / "alpha_selection.json", dict(alpha=best["alpha"], best_including_hard=overall["alpha"],
         criteria=ORDER, formal_candidates="positive alpha only", trials=trials))
    print("Selected joint soft alpha", best["alpha"], flush=True)
    out = ROOT / "full_train_soft"
    if not (out / "metrics.json").is_file():
        run([*train_command(out, best["alpha"]), "--save", "--final-only"], [2, 3], out)
    # Publish the full-epoch loss and validation rankings before the longer test evaluation.
    plot_command = [PYTHON, "-m", "results_12_3_noon.plot_metrics"]
    subprocess.run(plot_command, check=False)
    test = ROOT / "evaluation_soft"
    if not (test / "metrics.json").is_file():
        run(["evaluate_recommender.py", "--checkpoints", f"soft_sft={out / 'checkpoint'}",
             "--domains", *DOMAINS, "--split", "test", "--user-batch-size", "8",
             "--output-dir", str(test), "--device", "cuda"], list(range(8)), test)
    subprocess.run(plot_command, check=True)
    print("Finished three-domain soft training and test evaluation", flush=True)


if __name__ == "__main__":
    main()
