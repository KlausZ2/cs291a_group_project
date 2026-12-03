"""Evaluate recommendation SFT checkpoints with constrained SID beams."""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from transformers import AutoTokenizer

from onerec.catalog import DOMAINS, SIDCatalog
from onerec.data import RecommendationDataset, load_keyword_item_ids
from onerec.modeling import build_from_checkpoint, read_adapter_config
from onerec.training import cleanup_distributed, set_seed, setup_distributed


def checkpoint_argument(value: str) -> tuple[str, str]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("checkpoint must have the form NAME=PATH")
    name, path = value.split("=", 1)
    return name, path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoints", nargs="+", type=checkpoint_argument, required=True)
    parser.add_argument("--catalog", default="artifacts/onerec/catalog.json")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--domains", nargs="+", default=list(DOMAINS), choices=DOMAINS)
    parser.add_argument("--split", default="test", choices=("valid", "test"))
    parser.add_argument("--output-dir", default="outputs/evaluation")
    parser.add_argument("--metrics-k", nargs="+", type=int, default=[5, 10, 20])
    parser.add_argument("--beam-size", type=int, default=20)
    parser.add_argument("--max-history", type=int, default=20)
    parser.add_argument("--max-users-per-domain", type=int, default=0)
    parser.add_argument("--user-batch-size", type=int, default=8)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dtype", default="auto", choices=("auto", "bfloat16", "float16", "float32"))
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def left_pad(sequences: list[list[int]], pad_token_id: int, device: torch.device):
    max_length = max(map(len, sequences))
    ids, masks = [], []
    for sequence in sequences:
        padding = max_length - len(sequence)
        ids.append([pad_token_id] * padding + sequence)
        masks.append([0] * padding + [1] * len(sequence))
    input_ids = torch.tensor(ids, dtype=torch.long, device=device)
    attention_mask = torch.tensor(masks, dtype=torch.long, device=device)
    position_ids = attention_mask.cumsum(dim=-1) - 1
    position_ids.masked_fill_(attention_mask.eq(0), 0)
    return input_ids, attention_mask, position_ids


@torch.inference_mode()
def cached_token_step(model, token_ids, attention_mask, cache, device):
    tokens = torch.tensor(token_ids, dtype=torch.long, device=device).unsqueeze(1)
    # RoPE positions count real tokens, while cache slots include left padding.
    position_ids = attention_mask.sum(dim=-1, keepdim=True)
    next_mask = torch.cat(
        (
            attention_mask,
            torch.ones((attention_mask.shape[0], 1), dtype=attention_mask.dtype, device=device),
        ),
        dim=1,
    )
    hidden, cache = model.cached_hidden_states(
        tokens,
        next_mask,
        past_key_values=cache,
        position_ids=position_ids,
    )
    return hidden[:, -1].float(), next_mask, cache


@torch.inference_mode()
def constrained_beam_batch(
    model,
    prompts: list[list[int]],
    catalog: SIDCatalog,
    valid: dict[tuple[int, ...], tuple[int, ...]],
    final_lookup: dict[tuple[int, ...], str],
    beam_size: int,
    pad_token_id: int,
    device: torch.device,
) -> list[list[str]]:
    layout = catalog.layout
    sequences = [prompt + [layout.begin_id] for prompt in prompts]
    input_ids, attention_mask, position_ids = left_pad(sequences, pad_token_id, device)
    hidden, cache = model.cached_hidden_states(
        input_ids, attention_mask, position_ids=position_ids
    )
    hidden = hidden[:, -1].float()

    # Select layer-0 codes from one prompt state per user.
    root_values = valid[()]
    root_indices = [layout.code_index(0, value) for value in root_values]
    root_weight = model.item_embeddings[root_indices].detach().float()
    root_log_probs = F.log_softmax(hidden @ root_weight.T, dim=-1)
    take = min(beam_size, len(root_values))
    top_scores, top_positions = torch.topk(root_log_probs, k=take, dim=-1)
    top_scores_list = top_scores.cpu().tolist()
    top_positions_list = top_positions.cpu().tolist()

    # Repeat each user's prompt cache for its selected beams, then drop unused repeats.
    cache.batch_repeat_interleave(beam_size)
    repeated_mask = attention_mask.repeat_interleave(beam_size, dim=0)
    cache_rows, owners, prefixes, scores, next_tokens = [], [], [], [], []
    for owner in range(len(prompts)):
        for rank in range(take):
            code = root_values[top_positions_list[owner][rank]]
            cache_rows.append(owner * beam_size + rank)
            owners.append(owner)
            prefixes.append((code,))
            scores.append(top_scores_list[owner][rank])
            next_tokens.append(layout.code_id(0, code))
    cache_rows_tensor = torch.tensor(cache_rows, dtype=torch.long, device=device)
    cache.batch_select_indices(cache_rows_tensor)
    attention_mask = repeated_mask.index_select(0, cache_rows_tensor)
    hidden, attention_mask, cache = cached_token_step(
        model, next_tokens, attention_mask, cache, device
    )

    # hidden after code[d-1] predicts code[d], with the last depth predicting collision.
    for depth in range(1, layout.num_layers + 1):
        candidates: dict[int, list[tuple[float, int, tuple[int, ...], int]]] = defaultdict(list)
        for row, (owner, prefix, old_score) in enumerate(zip(owners, prefixes, scores)):
            allowed = valid.get(prefix, ())
            if not allowed:
                continue
            if depth < layout.num_layers:
                token_indices = [layout.code_index(depth, value) for value in allowed]
            else:
                token_indices = [layout.collision_index(value) for value in allowed]
            weight = model.item_embeddings[token_indices].detach().float()
            log_probs = F.log_softmax(hidden[row] @ weight.T, dim=-1)
            for log_prob, value in zip(log_probs.cpu().tolist(), allowed):
                candidates[owner].append(
                    (old_score + log_prob, row, prefix + (value,), value)
                )

        selected = []
        for owner in range(len(prompts)):
            ranked = sorted(candidates[owner], key=lambda value: value[0], reverse=True)
            selected.extend((owner, *value) for value in ranked[:beam_size])
        owners = [value[0] for value in selected]
        scores = [value[1] for value in selected]
        parent_rows = [value[2] for value in selected]
        prefixes = [value[3] for value in selected]
        selected_values = [value[4] for value in selected]
        if depth == layout.num_layers:
            break

        parent_tensor = torch.tensor(parent_rows, dtype=torch.long, device=device)
        cache.batch_select_indices(parent_tensor)
        attention_mask = attention_mask.index_select(0, parent_tensor)
        next_tokens = [layout.code_id(depth, value) for value in selected_values]
        hidden, attention_mask, cache = cached_token_step(
            model, next_tokens, attention_mask, cache, device
        )

    results = [[] for _ in prompts]
    for owner, prefix in zip(owners, prefixes):
        asin = final_lookup.get(prefix)
        if asin is not None:
            results[owner].append(asin)
    return results


def metric_accumulator(ks: list[int]) -> dict[str, float]:
    result = {"users": 0.0, "mrr": 0.0}
    for k in ks:
        result[f"Recall@{k}"] = 0.0
        result[f"NDCG@{k}"] = 0.0
    return result


def add_result(metrics: dict[str, float], ranked: list[str], target: str, ks: list[int]) -> None:
    metrics["users"] += 1
    try:
        rank = ranked.index(target) + 1
    except ValueError:
        rank = math.inf
    if math.isfinite(rank):
        metrics["mrr"] += 1.0 / rank
    for k in ks:
        if rank <= k:
            metrics[f"Recall@{k}"] += 1.0
            metrics[f"NDCG@{k}"] += 1.0 / math.log2(rank + 1)


def finish_metrics(metrics: dict[str, float]) -> dict[str, float | int]:
    users = int(metrics["users"])
    result: dict[str, float | int] = {"users": users}
    for key, value in metrics.items():
        if key != "users":
            result[key] = value / max(users, 1)
    return result


def distributed_sum_metrics(metrics: dict[str, float], device: torch.device) -> dict[str, float]:
    if not dist.is_initialized():
        return metrics
    keys = list(metrics)
    values = torch.tensor([metrics[key] for key in keys], dtype=torch.float64, device=device)
    dist.all_reduce(values, op=dist.ReduceOp.SUM)
    return dict(zip(keys, values.cpu().tolist()))


@torch.inference_mode()
def evaluate_rankings(model, datasets, catalog, context, ks, beam_size, user_batch_size, name=None):
    device = context.device
    all_results = {}
    for dataset in datasets:
        domain = dataset.domain
        raw_valid, final_lookup = catalog.domain_trie(domain)
        valid = {prefix: tuple(sorted(values)) for prefix, values in raw_valid.items()}
        metrics = metric_accumulator(ks)
        local_indices = list(range(context.rank, len(dataset), context.world_size))
        for local_start in range(0, len(local_indices), user_batch_size):
            batch_indices = local_indices[local_start : local_start + user_batch_size]
            prompt_targets = [dataset.prompt_and_target(index) for index in batch_indices]
            prompts = [row[0] for row in prompt_targets]
            targets = [row[1] for row in prompt_targets]
            rankings = constrained_beam_batch(
                model,
                prompts,
                catalog,
                valid,
                final_lookup,
                beam_size,
                dataset.tokenizer.pad_token_id,
                device,
            )
            for ranked, target in zip(rankings, targets):
                add_result(metrics, ranked, target, ks)
            if name and context.is_main and (
                local_start == 0 or (local_start // user_batch_size) % 100 == 0
            ):
                processed = min(
                    len(dataset),
                    (local_start + len(batch_indices)) * context.world_size,
                )
                print(
                    f"{name} {domain}: evaluated about {processed}/{len(dataset)} users "
                    f"across {context.world_size} ranks",
                    flush=True,
                )
        metrics = distributed_sum_metrics(metrics, device)
        all_results[domain] = finish_metrics(metrics)
    domain_metrics = tuple(all_results.values())
    metric_keys = [key for key in domain_metrics[0] if key != "users"]
    all_results["macro"] = {
        key: float(np.mean([domain[key] for domain in domain_metrics]))
        for key in metric_keys
    }
    return all_results


def evaluate_checkpoint(name, checkpoint, args, catalog, context):
    config = read_adapter_config(checkpoint)
    tokenizer = AutoTokenizer.from_pretrained(config["base_model"])
    model = build_from_checkpoint(
        checkpoint, device=context.device, dtype=args.dtype, gradient_checkpointing=False
    )
    model.eval()
    keywords_dir = config.get("arguments", {}).get("keywords_dir")
    datasets = [
        RecommendationDataset(
            args.data_dir, domain, args.split, catalog, tokenizer,
            max_history=args.max_history, max_examples=args.max_users_per_domain, seed=args.seed,
            keyword_item_ids=(
                load_keyword_item_ids(keywords_dir, domain, catalog, tokenizer)
                if keywords_dir else None
            ),
        )
        for domain in args.domains
    ]
    all_results = evaluate_rankings(
        model, datasets, catalog, context, args.metrics_k, args.beam_size, args.user_batch_size, name
    )
    all_results["parameters"] = config.get("trainable_parameters") or model.trainable_parameter_summary()
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return all_results


def markdown_table(results: dict, ks: list[int]) -> str:
    metric_names = [f"Recall@{k}" for k in ks] + [f"NDCG@{k}" for k in ks] + ["mrr"]
    lines = [
        "| Model | Domain | " + " | ".join(metric_names) + " |",
        "|---|---|" + "---:|" * len(metric_names),
    ]
    for model_name, model_results in results.items():
        for domain, values in model_results.items():
            if domain in ("parameters",):
                continue
            formatted = " | ".join(f"{float(values[key]):.6f}" for key in metric_names)
            lines.append(f"| {model_name} | {domain} | {formatted} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    if args.beam_size < max(args.metrics_k):
        raise ValueError("beam-size must be at least max(metrics-k)")
    set_seed(args.seed)
    context = setup_distributed(args.device)
    catalog = SIDCatalog.load(args.catalog)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    for name, checkpoint in args.checkpoints:
        results[name] = evaluate_checkpoint(name, checkpoint, args, catalog, context)
    payload = {
        "split": args.split,
        "beam_size": args.beam_size,
        "max_users_per_domain": args.max_users_per_domain,
        "results": results,
    }
    table = markdown_table(results, args.metrics_k)
    if context.is_main:
        with open(output_dir / "metrics.json", "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
        with open(output_dir / "comparison.md", "w", encoding="utf-8") as handle:
            handle.write(table)
        print(table)
        print(f"Saved metrics to {output_dir}")
    cleanup_distributed()


if __name__ == "__main__":
    main()
