"""Full-parameter continuation with exact context-weighted SID cross-entropy."""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from contextlib import nullcontext
from functools import lru_cache, partial
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.utils.data import ConcatDataset, DataLoader
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

from evaluate_recommender import evaluate_rankings
from onerec.catalog import DOMAINS, SIDCatalog
from onerec.data import RecommendationDataset, load_keyword_item_ids
from onerec.modeling import build_from_checkpoint, read_adapter_config
from onerec.training import cleanup_distributed, save_rolling_checkpoint, set_seed, setup_distributed, wrap_distributed
from .prepare import ROOT, dump


class PrefixDataset:
    def __init__(self, dataset, alpha, max_examples, seed):
        self.dataset = dataset
        self.alpha = alpha
        self.labels = []
        paths = ROOT / "data" / dataset.domain / "train_labels.jsonl"
        with paths.open() as source:
            for idx, line in enumerate(source):
                user, j, asin, candidates, _ = json.loads(line)
                u, history, target = dataset.examples[idx]
                if (u, len(history), target) != (user, j, asin):
                    raise ValueError(f"Cached label mismatch at training prefix {idx}")
                self.labels.append(candidates)
        if len(self.labels) != len(dataset):
            raise ValueError("Wrong number of cached labels")
        self.indices = list(range(len(dataset)))
        if 0 < max_examples < len(dataset):
            self.indices = random.Random(seed).sample(self.indices, max_examples)
        item_ids = dataset.keyword_item_ids
        self.target_lengths = [len(item_ids[dataset.examples[k][2]]) + 1 for k in self.indices]
        self.lengths = [sum(len(item_ids[i]) + 1 for i in dataset.examples[k][1][-dataset.max_history:])
                        + len(item_ids[dataset.examples[k][2]]) for k in self.indices]

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        k = self.indices[i]
        prompt, true = self.dataset.prompt_and_target(k)
        target = self.dataset.keyword_item_ids[true] + [self.dataset.tokenizer.eos_token_id]
        choices = [(self.dataset.catalog.sid_ids(a), self.alpha * p) for a, p in self.labels[k]] if self.alpha else []
        return prompt, target, choices


def pack(rows, sid_length=6):
    """Pack the common history once. Each SID branch sees only its own causal prefix."""
    sequences, positions, segments = [], [], []
    read_batch, read_pos, tokens, weights = [], [], [], []
    for b, (prompt, target, choices) in enumerate(rows):
        n = len(prompt)
        seq, pos, seg = prompt.copy(), list(range(n)), [0] * n
        true_weight = 1.0 - sum(w for _, w in choices)
        for branch, (answer, w) in enumerate([(target, true_weight), *choices], 1):
            start = len(seq)
            seq.extend(answer[:-1])
            pos.extend(range(n, n + len(answer) - 1))
            seg.extend([branch] * (len(answer) - 1))
            # Every SID starts with the same begin token, so score it only once.
            first = 0 if branch == 1 else 1
            for j in range(first, len(answer)):
                read_batch.append(b)
                read_pos.append(n - 1 if j == 0 else start + j - 1)
                tokens.append(answer[j])
                weights.append(1.0 if j == 0 or j >= sid_length else w)
        sequences.append(seq)
        positions.append(pos)
        segments.append(seg)
    m = max(map(len, sequences))

    def padded(xs, pad):
        return torch.tensor([x + [pad] * (m - len(x)) for x in xs], dtype=torch.long)

    return (padded(sequences, 0), padded(positions, 0), padded(segments, -1),
            torch.tensor(read_batch), torch.tensor(read_pos), torch.tensor(tokens),
            torch.tensor(weights, dtype=torch.float32))


class WeightedSID(torch.nn.Module):
    def __init__(self, network):
        super().__init__()
        self.network = network

    def forward(self, ids, positions, segments, batch_idx, read_pos, labels, weights):
        net = self.network
        # Segment zero is the user's history. All other segments are independent answers.
        distance = positions[:, :, None] - positions[:, None, :]
        keys = segments[:, None, :]
        allowed = (distance >= 0) & ((keys == 0) | (segments[:, :, None] == keys)) & (keys >= 0)
        masks = {"full_attention": allowed[:, None],
                 "sliding_attention": (allowed & (distance < net.base_model.config.sliding_window))[:, None]}
        hidden = net.base_model.model(inputs_embeds=net.input_embeddings(ids),
                                      position_ids=positions, attention_mask=masks,
                                      use_cache=False, return_dict=True).last_hidden_state
        logits = net.output_logits(hidden[batch_idx, read_pos])
        nll = F.cross_entropy(logits.float(), labels, reduction="none")
        return (nll * weights).sum()


def global_batches(lengths, batch, seed):
    rng = random.Random(seed)
    ids = list(range(len(lengths)))
    rng.shuffle(ids)
    # Sort inside random pools to reduce padding, then shuffle the resulting batches.
    batches = []
    for start in range(0, len(ids), batch * 16):
        pool = sorted(ids[start:start + batch * 16], key=lengths.__getitem__)
        batches.extend(pool[j:j + batch] for j in range(0, len(pool), batch))
    rng.shuffle(batches)
    return batches


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--alpha", required=True, type=float)
    parser.add_argument("--train-limit", type=int, default=0)
    parser.add_argument("--valid-limit", type=int, default=4096)
    parser.add_argument("--micro", type=int, default=24)
    parser.add_argument("--global-batch", type=int, default=192)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--domains", nargs="+", default=list(DOMAINS), choices=DOMAINS)
    parser.add_argument("--save", action="store_true")
    parser.add_argument("--final-only", action="store_true", help="Save the final checkpoint only")
    args = parser.parse_args()
    if not 0 <= args.alpha <= 1:
        raise ValueError("Alpha must be in [0,1]")
    set_seed(42)
    ctx = setup_distributed("cuda")
    if ctx.device.type != "cuda":
        raise RuntimeError("Training requires CUDA")
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    if args.global_batch % (ctx.world_size * args.micro):
        raise ValueError("Global batch must be divisible by micro batch times ranks")
    source = Path(args.checkpoint).resolve(strict=True)
    cfg = read_adapter_config(source)
    if cfg.get("mode") != "full_finetune" or not cfg.get("backbone_dir"):
        raise ValueError("Expected a complete full-SFT recommendation checkpoint")
    catalog = SIDCatalog.load(cfg["catalog"])
    tokenizer = AutoTokenizer.from_pretrained(cfg["base_model"])
    keywords_dir = cfg["arguments"]["keywords_dir"]
    # Only the three constant prompt fragments go through encode after this point.
    tokenizer.encode = lru_cache(maxsize=16)(tokenizer.encode)
    domains = args.domains
    train_domains, valid_sets = [], []
    for domain in domains:
        kw = load_keyword_item_ids(keywords_dir, domain, catalog, tokenizer)
        ds = RecommendationDataset("data", domain, "train", catalog, tokenizer, keyword_item_ids=kw)
        train_domains.append(PrefixDataset(ds, args.alpha, args.train_limit, 42))
        valid_sets.append(RecommendationDataset("data", domain, "valid", catalog, tokenizer,
                                                max_examples=args.valid_limit, seed=42, keyword_item_ids=kw))
    train = ConcatDataset(train_domains)
    lengths = [n for subset in train_domains for n in subset.lengths]
    target_lengths = [n for subset in train_domains for n in subset.target_lengths]
    valid_users = sum(map(len, valid_sets))
    network = build_from_checkpoint(source, ctx.device, dtype="float32", gradient_checkpointing=False)
    network.enable_full_finetuning()
    if network.base_model.config._attn_implementation != "sdpa":
        raise ValueError("Packed bool attention masks require PyTorch SDPA")
    wrapped = wrap_distributed(WeightedSID(network), ctx)
    if ctx.world_size > 1:
        from torch.distributed.algorithms.ddp_comm_hooks.default_hooks import bf16_compress_hook
        wrapped.register_comm_hook(None, bf16_compress_hook)
    optim = torch.optim.AdamW(wrapped.parameters(), lr=args.lr, betas=(.9, .95),
                              weight_decay=.01, fused=True)
    batches = global_batches(lengths, args.global_batch, 42)
    sched = get_cosine_schedule_with_warmup(optim, max(1, int(.03 * len(batches))), len(batches))
    sid_len = len(catalog.sid_ids(ds.examples[0][2]))
    # Each rank has the same number of microsteps. Padding has exactly zero loss weight.
    slices, counts, padding = [], [], []
    for batch in batches:
        n_micro = math.ceil(len(batch) / (args.micro * ctx.world_size))
        counts.append(n_micro)
        for j in range(n_micro):
            local = batch[(j * args.micro * ctx.world_size + ctx.rank)::ctx.world_size][:args.micro]
            padding.append(not local)
            slices.append(local or batch[:1])
    loader = iter(DataLoader(train, batch_sampler=slices, collate_fn=partial(pack, sid_length=sid_len),
                             num_workers=1, pin_memory=True))
    args.output.mkdir(parents=True, exist_ok=True)
    metadata = dict(stage="recommendation_sft", mode="full_finetune", catalog=cfg["catalog"],
                    parent_checkpoint=str(source), parent_step=cfg["training_history"][-1]["step"],
                    trainable_parameters=network.trainable_parameter_summary(), world_size=ctx.world_size,
                    effective_global_batch_size=args.global_batch,
                    train_examples_by_domain=dict(zip(domains, map(len, train_domains))),
                    arguments={**vars(args), "output": str(args.output), "keywords_dir": keywords_dir,
                               "seed": 42, "max_history": 20, "epochs": 1},
                    precision="BF16 autocast with FP32 master weights and AdamW states",
                    objective="Exact weighted full-vocabulary SID sequence CE plus true-item keyword and EOS CE")
    if ctx.is_main:
        dump(args.output / "config.json", metadata)
        print(f"alpha={args.alpha} examples={len(train)} valid={valid_users} steps={len(batches)} "
              f"trainable={metadata['trainable_parameters']['trainable']} gpus={ctx.world_size}", flush=True)
    cursor = 0
    total_loss = torch.zeros(2, dtype=torch.float64, device=ctx.device)
    start = time.monotonic()
    for step, n_micro in enumerate(counts, 1):
        # Normalize once over real supervised token mass in the whole global batch.
        denom = sum(target_lengths[k] for k in batches[step - 1])
        for j in range(n_micro):
            batch = [t.to(ctx.device, non_blocking=True) for t in next(loader)]
            scale = 0.0 if padding[cursor] else 1.0
            cursor += 1
            sync = wrapped.no_sync() if ctx.world_size > 1 and j + 1 < n_micro else nullcontext()
            with sync, torch.autocast("cuda", dtype=torch.bfloat16):
                numerator = wrapped(*batch)
                objective = numerator * (ctx.world_size * scale / denom)
                objective.backward()
            total_loss[0] += numerator.detach().double() * scale
            total_loss[1] += batch[-1].sum().double() * scale
        norm = torch.nn.utils.clip_grad_norm_(wrapped.parameters(), 1., error_if_nonfinite=True)
        optim.step()
        sched.step()
        optim.zero_grad(set_to_none=True)
        if args.save and not args.final_only and ctx.is_main and (step == 20 or step % 200 == 0) and step < len(batches):
            save_rolling_checkpoint(network, args.output / "checkpoint",
                                    {**metadata, "training_history": [{"epoch": step / len(batches),
                                                                      "step": step}]})
        if ctx.is_main and (step == 1 or step % 10 == 0 or step == len(batches)):
            print(f"step={step}/{len(batches)} local_mean_loss={(total_loss[0]/total_loss[1]).item():.5f} "
                  f"grad_norm={norm.item():.3f} elapsed={time.monotonic()-start:.1f}s "
                  f"peak_GiB={torch.cuda.max_memory_allocated()/2**30:.2f}", flush=True)
    if ctx.world_size > 1:
        dist.all_reduce(total_loss)
    train_seconds = time.monotonic() - start
    if args.save and ctx.is_main:
        save_rolling_checkpoint(network, args.output / "checkpoint",
                                {**metadata, "training_history": [{"epoch": 1, "step": len(batches)}]})
    network.eval()
    # Keep ranking precision consistent with the original FP32 evaluator.
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    rank = evaluate_rankings(network, valid_sets, catalog, ctx, (5, 10, 20), 20, 8)
    if ctx.is_main:
        result = dict(alpha=args.alpha, train_examples=len(train), valid_users=valid_users, steps=len(batches),
                      train_loss=(total_loss[0]/total_loss[1]).item(), train_seconds=round(train_seconds, 2),
                      validation=rank["macro"], validation_by_domain=rank, peak_GiB=torch.cuda.max_memory_allocated()/2**30)
        dump(args.output / "metrics.json", result)
        print(json.dumps(result), flush=True)
    cleanup_distributed()


if __name__ == "__main__":
    main()
