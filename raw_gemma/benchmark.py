"""Evaluate an untouched Gemma model as a zero-shot Amazon item ranker.

The protocol follows LLMRank's random-candidate experiment: for every user,
the held-out positive is mixed with randomly sampled negatives and the LLM is
asked to rank the candidates from a chronological text history.  No adapter,
SID, recommendation training, or interaction-derived score is used.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import math
import random
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Iterable, Sequence

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from onerec.catalog import DOMAINS, SIDCatalog, read_sequence_file


@dataclass(frozen=True)
class BenchmarkExample:
    domain: str
    user: str
    history: tuple[str, ...]
    target: str


@dataclass(frozen=True)
class BenchmarkConfig:
    model_path: str = "gemma-3-270m-it"
    catalog_path: str = "artifacts/onerec/catalog.json"
    data_dir: str = "data"
    output_dir: str = "outputs/raw_gemma"
    domains: tuple[str, ...] = DOMAINS
    split: str = "test"
    candidate_size: int = 20
    max_history: int = 20
    max_users_per_domain: int = 200
    metrics_k: tuple[int, ...] = (1, 5, 10, 20)
    bootstrap_rounds: int = 1
    batch_size: int = 2
    max_new_tokens: int = 128
    seed: int = 42
    device: str = "auto"
    dtype: str = "auto"
    save_examples_per_domain: int = 3


def _stable_seed(seed: int, *parts: object) -> int:
    text = "\x1f".join([str(seed), *(str(part) for part in parts)])
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


def load_leave_one_out_examples(
    data_dir: str | Path,
    domain: str,
    split: str = "test",
) -> list[BenchmarkExample]:
    """Build the exact valid/test histories used by RecommendationDataset."""
    if split not in ("valid", "test"):
        raise ValueError("split must be 'valid' or 'test'")
    split_dir = Path(data_dir) / "splits" / domain
    train_rows = read_sequence_file(split_dir / "train.txt")
    target_rows = dict(read_sequence_file(split_dir / f"{split}.txt"))
    valid_rows = dict(read_sequence_file(split_dir / "valid.txt"))
    examples = []
    for user, train_items in train_rows:
        if user not in target_rows or len(target_rows[user]) != 1:
            raise ValueError(f"Expected one {split} target for user {user!r}")
        history = list(train_items)
        if split == "test":
            history.extend(valid_rows[user])
        examples.append(
            BenchmarkExample(domain, user, tuple(history), target_rows[user][0])
        )
    return examples


def select_examples(
    examples: Sequence[BenchmarkExample], max_users: int, seed: int
) -> list[BenchmarkExample]:
    examples = list(examples)
    if max_users and len(examples) > max_users:
        # Match RecommendationDataset's deterministic random user subsample.
        return random.Random(seed).sample(examples, max_users)
    return examples


def sample_candidates(
    example: BenchmarkExample,
    domain_asins: Sequence[str],
    candidate_size: int,
    seed: int,
) -> tuple[str, ...]:
    """Return a fixed oracle candidate pool: one target plus random negatives."""
    if candidate_size < 2:
        raise ValueError("candidate_size must be at least 2")
    excluded = set(example.history)
    excluded.add(example.target)
    negative_pool = [asin for asin in domain_asins if asin not in excluded]
    if len(negative_pool) < candidate_size - 1:
        raise ValueError(
            f"{example.domain} has only {len(negative_pool)} eligible negatives, "
            f"but {candidate_size - 1} were requested"
        )
    rng = random.Random(_stable_seed(seed, example.domain, example.user, "pool"))
    negatives = rng.sample(negative_pool, candidate_size - 1)
    return tuple([example.target, *negatives])


def _title(row: dict, max_chars: int = 220) -> str:
    text = str(row.get("text") or row.get("asin") or "")
    first_line = text.splitlines()[0]
    if first_line.startswith("Title: "):
        first_line = first_line[len("Title: ") :]
    value = re.sub(r"\s+", " ", html.unescape(first_line)).strip()
    if len(value) > max_chars:
        value = value[: max_chars - 1].rstrip() + "…"
    return value


def shuffled_candidates(
    candidates: Sequence[str], example: BenchmarkExample, seed: int, round_index: int
) -> tuple[str, ...]:
    result = list(candidates)
    rng = random.Random(
        _stable_seed(seed, example.domain, example.user, "order", round_index)
    )
    rng.shuffle(result)
    return tuple(result)


def build_prompt(
    example: BenchmarkExample,
    candidate_asins: Sequence[str],
    items_by_asin: dict[str, dict],
    max_history: int,
) -> str:
    """Build a recency-focused, listwise zero-shot ranking instruction."""
    history = list(example.history[-max_history:])
    history_lines = [
        f"{position + 1}. {_title(items_by_asin[asin])}"
        for position, asin in enumerate(history)
    ]
    width = max(2, len(str(len(candidate_asins) - 1)))
    candidate_lines = [
        f"C{position:0{width}d} | {_title(items_by_asin[asin])}"
        for position, asin in enumerate(candidate_asins)
    ]
    most_recent = _title(items_by_asin[history[-1]]) if history else "(none)"
    return (
        "You are a zero-shot Amazon next-product recommender.\n"
        "The purchase history below is chronological (oldest to newest). Rank "
        "all candidate products by how likely the user is to purchase each one "
        "next. The candidate order is random and must not affect your ranking.\n\n"
        "Purchase history:\n"
        + ("\n".join(history_lines) if history_lines else "(empty)")
        + f"\n\nThe most recent purchase is: {most_recent}\n\n"
        "Candidate products:\n"
        + "\n".join(candidate_lines)
        + "\n\nReturn every candidate ID exactly once, most likely first. Return only "
        "a comma-separated list of IDs such as Cxx, Cyy. Do not return titles, "
        "explanations, scores, or products outside the candidate list."
    )


def parse_candidate_ids(text: str, candidate_size: int) -> list[int]:
    """Extract unique valid Cxx identifiers in their generated order."""
    found = []
    seen = set()
    for match in re.finditer(r"(?i)(?<![A-Za-z0-9])C\s*0*(\d+)(?!\d)", text):
        value = int(match.group(1))
        if 0 <= value < candidate_size and value not in seen:
            found.append(value)
            seen.add(value)
    return found


def complete_ranking(parsed: Sequence[int], candidate_size: int) -> list[int]:
    """Append missing IDs in randomized prompt order for a total permutation."""
    seen = set(parsed)
    return [*parsed, *(index for index in range(candidate_size) if index not in seen)]


def _resolve_device(value: str) -> torch.device:
    if value == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(value)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    return device


def _resolve_dtype(value: str, device: torch.device) -> torch.dtype:
    choices = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    if value != "auto":
        if value not in choices:
            raise ValueError(f"Unsupported dtype: {value}")
        return choices[value]
    if device.type == "cuda":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.float32


class RawGemmaRanker:
    """Thin inference-only wrapper around the original Hugging Face model."""

    def __init__(self, model_path: str | Path, device: str = "auto", dtype: str = "auto"):
        self.model_path = str(model_path)
        self.device = _resolve_device(device)
        self.dtype = _resolve_dtype(dtype, self.device)
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_path, dtype=self.dtype
        ).to(self.device)
        self.model.requires_grad_(False)
        self.model.eval()
        # The local generation config contains sampling-only defaults; clear them
        # for deterministic greedy decoding and warning-free notebook output.
        self.model.generation_config.do_sample = False
        self.model.generation_config.temperature = None
        self.model.generation_config.top_p = None
        self.model.generation_config.top_k = None
        self.total_parameters = sum(p.numel() for p in self.model.parameters())
        self.max_context = int(
            getattr(self.model.config, "max_position_embeddings", 32768)
        )

    def render_prompt(self, prompt: str) -> str:
        if getattr(self.tokenizer, "chat_template", None):
            return self.tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
        return prompt

    @torch.inference_mode()
    def generate(
        self,
        prompts: Sequence[str],
        batch_size: int,
        max_new_tokens: int,
        progress: Callable[[int, int], None] | None = None,
    ) -> tuple[list[str], list[int], float]:
        rendered = [self.render_prompt(prompt) for prompt in prompts]
        texts: list[str] = []
        prompt_lengths: list[int] = []
        started = time.perf_counter()
        for start in range(0, len(rendered), batch_size):
            batch = rendered[start : start + batch_size]
            encoded = self.tokenizer(
                batch, return_tensors="pt", padding=True, add_special_tokens=False
            ).to(self.device)
            lengths = encoded.attention_mask.sum(dim=1).cpu().tolist()
            if max(lengths) + max_new_tokens > self.max_context:
                raise ValueError(
                    f"Prompt ({max(lengths)} tokens) + generation "
                    f"({max_new_tokens}) exceeds model context {self.max_context}"
                )
            generated = self.model.generate(
                **encoded,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                use_cache=True,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )
            continuation = generated[:, encoded.input_ids.shape[1] :]
            texts.extend(self.tokenizer.batch_decode(continuation, skip_special_tokens=True))
            prompt_lengths.extend(int(value) for value in lengths)
            if progress is not None:
                progress(min(start + len(batch), len(rendered)), len(rendered))
        return texts, prompt_lengths, time.perf_counter() - started


def _empty_metrics(ks: Sequence[int]) -> dict[str, float]:
    values = {"users": 0.0, "mrr": 0.0}
    for k in ks:
        values[f"Recall@{k}"] = 0.0
        values[f"NDCG@{k}"] = 0.0
    return values


def _add_rank(metrics: dict[str, float], rank: int, ks: Sequence[int]) -> None:
    metrics["users"] += 1
    metrics["mrr"] += 1.0 / rank
    for k in ks:
        if rank <= k:
            metrics[f"Recall@{k}"] += 1.0
            metrics[f"NDCG@{k}"] += 1.0 / math.log2(rank + 1)


def _finish_metrics(metrics: dict[str, float]) -> dict[str, float | int]:
    users = int(metrics["users"])
    return {
        key: (users if key == "users" else value / max(users, 1))
        for key, value in metrics.items()
    }


def random_expected_metrics(
    candidate_size: int, ks: Sequence[int], users: int
) -> dict[str, float | int]:
    result: dict[str, float | int] = {
        "users": users,
        "mrr": sum(1.0 / rank for rank in range(1, candidate_size + 1))
        / candidate_size,
    }
    for k in ks:
        effective_k = min(k, candidate_size)
        result[f"Recall@{k}"] = effective_k / candidate_size
        result[f"NDCG@{k}"] = sum(
            1.0 / math.log2(rank + 1) for rank in range(1, effective_k + 1)
        ) / candidate_size
    return result


def _macro(results: dict[str, dict], domains: Sequence[str]) -> dict[str, float]:
    keys = [key for key in results[domains[0]] if key != "users"]
    return {
        key: float(np.mean([float(results[domain][key]) for domain in domains]))
        for key in keys
    }


def _markdown_table(payload: dict) -> str:
    ks = payload["config"]["metrics_k"]
    metric_names = (
        [f"Recall@{k}" for k in ks]
        + [f"NDCG@{k}" for k in ks]
        + ["mrr"]
    )
    lines = [
        "| Model | Domain | Users | " + " | ".join(metric_names) + " |",
        "|---|---|---:|" + "---:|" * len(metric_names),
    ]
    for model_name in ("raw_gemma", "random_expected"):
        for domain in [*payload["config"]["domains"], "macro"]:
            values = payload["results"][model_name][domain]
            users = values.get("users", "—")
            formatted = " | ".join(
                f"{float(values[name]):.6f}" for name in metric_names
            )
            lines.append(f"| {model_name} | {domain} | {users} | {formatted} |")
    return "\n".join(lines) + "\n"


def evaluate(config: BenchmarkConfig) -> dict:
    if config.split not in ("valid", "test"):
        raise ValueError("split must be valid or test")
    if config.bootstrap_rounds < 1:
        raise ValueError("bootstrap_rounds must be at least 1")
    if max(config.metrics_k) > config.candidate_size:
        raise ValueError("Every metrics_k value must be <= candidate_size")
    unknown_domains = set(config.domains) - set(DOMAINS)
    if unknown_domains:
        raise ValueError(f"Unknown domains: {sorted(unknown_domains)}")

    catalog = SIDCatalog.load(config.catalog_path)
    ranker = RawGemmaRanker(config.model_path, config.device, config.dtype)
    raw_results: dict[str, dict] = {}
    random_results: dict[str, dict] = {}
    diagnostics: dict[str, dict] = {}
    saved_examples: dict[str, list[dict]] = {}

    for domain in config.domains:
        examples = select_examples(
            load_leave_one_out_examples(config.data_dir, domain, config.split),
            config.max_users_per_domain,
            config.seed,
        )
        domain_asins = [row["asin"] for row in catalog.domain_items[domain]]
        pools = [
            sample_candidates(example, domain_asins, config.candidate_size, config.seed)
            for example in examples
        ]
        borda = [dict.fromkeys(pool, 0.0) for pool in pools]
        parsed_counts: list[int] = []
        prompt_token_counts: list[int] = []
        generation_seconds = 0.0
        domain_saved = [
            {
                "user": example.user,
                "history_asins": list(example.history[-config.max_history :]),
                "history_titles": [
                    _title(catalog.by_asin[asin])
                    for asin in example.history[-config.max_history :]
                ],
                "target_asin": example.target,
                "target_title": _title(catalog.by_asin[example.target]),
                "rounds": [],
            }
            for example in examples[: config.save_examples_per_domain]
        ]

        for round_index in range(config.bootstrap_rounds):
            ordered = [
                shuffled_candidates(pool, example, config.seed, round_index)
                for pool, example in zip(pools, examples)
            ]
            prompts = [
                build_prompt(example, candidates, catalog.by_asin, config.max_history)
                for example, candidates in zip(examples, ordered)
            ]

            def progress(done: int, total: int) -> None:
                print(
                    f"raw_gemma {domain} round {round_index + 1}/"
                    f"{config.bootstrap_rounds}: {done}/{total}",
                    flush=True,
                )

            outputs, token_counts, elapsed = ranker.generate(
                prompts,
                config.batch_size,
                config.max_new_tokens,
                progress=progress,
            )
            generation_seconds += elapsed
            prompt_token_counts.extend(token_counts)
            for index, (candidates, output) in enumerate(zip(ordered, outputs)):
                parsed = parse_candidate_ids(output, config.candidate_size)
                parsed_counts.append(len(parsed))
                ranking_indices = complete_ranking(parsed, config.candidate_size)
                for position, candidate_index in enumerate(ranking_indices):
                    asin = candidates[candidate_index]
                    borda[index][asin] += config.candidate_size - position
                if index < len(domain_saved):
                    domain_saved[index]["rounds"].append(
                        {
                            "candidate_asins_in_prompt_order": list(candidates),
                            "candidate_titles_in_prompt_order": [
                                _title(catalog.by_asin[asin]) for asin in candidates
                            ],
                            "prompt": prompts[index],
                            "raw_output": output,
                            "parsed_candidate_ids": parsed,
                            "parsed_fraction": len(parsed) / config.candidate_size,
                            "prompt_tokens": token_counts[index],
                        }
                    )

        metrics = _empty_metrics(config.metrics_k)
        for example, scores in zip(examples, borda):
            ranking = sorted(scores, key=lambda asin: (-scores[asin], asin))
            rank = ranking.index(example.target) + 1
            _add_rank(metrics, rank, config.metrics_k)
        raw_results[domain] = _finish_metrics(metrics)
        random_results[domain] = random_expected_metrics(
            config.candidate_size, config.metrics_k, len(examples)
        )
        diagnostics[domain] = {
            "catalog_items": len(domain_asins),
            "evaluated_users": len(examples),
            "candidate_size": config.candidate_size,
            "oracle_target_in_candidate_rate": 1.0,
            "average_history_length_before_truncation": float(
                np.mean([len(example.history) for example in examples])
            ),
            "average_history_length_in_prompt": float(
                np.mean([min(len(example.history), config.max_history) for example in examples])
            ),
            "average_prompt_tokens": float(np.mean(prompt_token_counts)),
            "format_success_rate": float(np.mean([count > 0 for count in parsed_counts])),
            "full_ranking_generation_rate": float(
                np.mean([count == config.candidate_size for count in parsed_counts])
            ),
            "average_generated_candidate_coverage": float(
                np.mean(parsed_counts) / config.candidate_size
            ),
            "generation_seconds": generation_seconds,
        }
        saved_examples[domain] = domain_saved

    raw_results["macro"] = _macro(raw_results, config.domains)
    random_results["macro"] = _macro(random_results, config.domains)
    payload = {
        "protocol": {
            "name": "LLMRank-style zero-shot listwise reranking",
            "leave_one_out": (
                "test target = last interaction; prompt history = train + validation"
                if config.split == "test"
                else "validation target = penultimate interaction; prompt history = train"
            ),
            "candidate_sampling": (
                "held-out target plus uniformly sampled domain negatives; historical "
                "items excluded; candidates shuffled independently per round"
            ),
            "ranking": (
                "greedy listwise text generation; malformed or missing IDs are appended "
                "in randomized prompt order; optional rounds use Borda aggregation"
            ),
            "important_scope": (
                "Metrics measure oracle sampled-candidate reranking, not retrieval from "
                "the full domain catalog. Recall@candidate_size is therefore 1 by design."
            ),
        },
        "config": asdict(config),
        "model": {
            "class": type(ranker.model).__name__,
            "path": config.model_path,
            "total_parameters": ranker.total_parameters,
            "trainable_parameters": sum(
                p.numel() for p in ranker.model.parameters() if p.requires_grad
            ),
            "device": str(ranker.device),
            "dtype": str(ranker.dtype).replace("torch.", ""),
            "adapter_or_recommendation_training": False,
        },
        "results": {
            "raw_gemma": raw_results,
            "random_expected": random_results,
        },
        "diagnostics": diagnostics,
        "examples": saved_examples,
    }
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "metrics.json", "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
    table = _markdown_table(payload)
    with open(output_dir / "comparison.md", "w", encoding="utf-8") as handle:
        handle.write(table)
    print(table)
    print(f"Saved raw Gemma benchmark to {output_dir}", flush=True)
    return payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", default="gemma-3-270m-it")
    parser.add_argument("--catalog", default="artifacts/onerec/catalog.json")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--output-dir", default="outputs/raw_gemma")
    parser.add_argument("--domains", nargs="+", default=list(DOMAINS), choices=DOMAINS)
    parser.add_argument("--split", default="test", choices=("valid", "test"))
    parser.add_argument("--candidate-size", type=int, default=20)
    parser.add_argument("--max-history", type=int, default=20)
    parser.add_argument("--max-users-per-domain", type=int, default=200)
    parser.add_argument("--metrics-k", nargs="+", type=int, default=[1, 5, 10, 20])
    parser.add_argument("--bootstrap-rounds", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--dtype", default="auto", choices=("auto", "float32", "float16", "bfloat16")
    )
    parser.add_argument("--save-examples-per-domain", type=int, default=3)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    evaluate(
        BenchmarkConfig(
            model_path=args.model_path,
            catalog_path=args.catalog,
            data_dir=args.data_dir,
            output_dir=args.output_dir,
            domains=tuple(args.domains),
            split=args.split,
            candidate_size=args.candidate_size,
            max_history=args.max_history,
            max_users_per_domain=args.max_users_per_domain,
            metrics_k=tuple(args.metrics_k),
            bootstrap_rounds=args.bootstrap_rounds,
            batch_size=args.batch_size,
            max_new_tokens=args.max_new_tokens,
            seed=args.seed,
            device=args.device,
            dtype=args.dtype,
            save_examples_per_domain=args.save_examples_per_domain,
        )
    )


if __name__ == "__main__":
    main()
