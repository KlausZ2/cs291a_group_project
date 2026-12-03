"""Train the downloaded GenRec models on the local Amazon leave-one-out splits."""

from __future__ import annotations

import argparse
import json
import math
import random
import subprocess
import sys
import time
import zlib
from pathlib import Path
from typing import NamedTuple

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
UPSTREAM = HERE / "upstream" / "genrec"
sys.path[:0] = [str(ROOT), str(UPSTREAM), str(HERE / "upstream" / "deps")]

import numpy as np
import torch

from build_sequences import build_sequences
from genrec.models import HSTU, SASRec
from onerec.catalog import DOMAINS, SIDCatalog, read_sequence_file

HISTORY = 20
BATCH = 192
EPOCHS = 3
VALID_USERS = 2000
SEED = 42
KS = (5, 10, 20)
BEAM = 20
CODEBOOK = 256
USER_BUCKETS = 2000


class Examples(NamedTuple):
    histories: torch.Tensor
    timestamps: torch.Tensor
    users: torch.Tensor
    targets: torch.Tensor

    def take(self, indices):
        return Examples(*(value[indices] for value in self))


def read_examples(domain, catalog, with_timestamps, device):
    items = [row["asin"] for row in catalog.domain_items[domain]]
    ids = {item: offset for offset, item in enumerate(items, start=1)}
    path = ROOT / "data" / "splits" / domain
    training = read_sequence_file(path / "train.txt")
    validation = dict(read_sequence_file(path / "valid.txt"))
    testing = dict(read_sequence_file(path / "test.txt"))
    rng = random.Random(SEED)
    valid_users = set(rng.sample(range(len(training)), min(VALID_USERS, len(training))))

    timestamps = {}
    if with_timestamps:
        reviews, _ = build_sequences(ROOT / "data" / f"reviews_{domain}_5.json.gz")
        for user, history in training:
            ordered = sorted(reviews[user], key=lambda row: row[0])
            expected = history + validation[user] + testing[user]
            if [item for _, item in ordered] != expected:
                raise ValueError(f"Chronological review order does not match {path} for {user}")
            timestamps[user] = [stamp for stamp, _ in ordered]

    counts = (sum(len(history) - 1 for _, history in training), len(valid_users), len(training))
    arrays = [
        (np.zeros((n, HISTORY), dtype=np.int64), np.zeros((n, HISTORY), dtype=np.int64),
         np.empty(n, dtype=np.int64), np.empty(n, dtype=np.int64))
        for n in counts
    ]
    offsets = [0, 0, 0]
    for user_index, (user, history) in enumerate(training):
        sequence = [ids[item] for item in history + validation[user] + testing[user]]
        user_bucket = zlib.crc32(user.encode()) % USER_BUCKETS
        stamps = timestamps.get(user)
        for split, positions in enumerate((
            range(1, len(history)),
            [len(history)] if user_index in valid_users else [],
            [len(history) + 1],
        )):
            h, t, u, y = arrays[split]
            for position in positions:
                row = offsets[split]
                start = max(0, position - HISTORY)
                width = position - start
                h[row, -width:] = sequence[start:position]
                if stamps is not None:
                    t[row, -width:] = stamps[start:position]
                u[row] = user_bucket
                y[row] = sequence[position]
                offsets[split] += 1
    assert tuple(offsets) == counts
    return items, [Examples(*(torch.as_tensor(a, device=device) for a in split)) for split in arrays]


class LastItemHSTU(HSTU):
    def _compute_logits(self, hidden):
        # Score only the final position. Sampled-softmax training uses the inherited loss.
        return super()._compute_logits(hidden[:, -1:, :])


def sequential_model(name, count):
    if name == "SASRec":
        return SASRec(count, max_seq_len=HISTORY, embed_dim=50, num_heads=1,
                      num_blocks=2, ffn_dim=50, dropout=0.5, loss_type="bce")
    return LastItemHSTU(count, max_seq_len=HISTORY, embed_dim=64, num_heads=4,
                        dqk=16, dv=16, num_blocks=4, dropout=0.5, use_temporal_bias=True,
                        score_l2_norm=True, score_temperature=0.05)


def sequential_loss(name, model, batch):
    targets = torch.zeros_like(batch.histories)
    targets[:, -1] = batch.targets
    if name == "HSTU":
        _, loss = model(batch.histories, batch.timestamps, targets, sampled_softmax=True, num_negatives=512)
    else:
        negatives = torch.randint_like(batch.targets, 1, model.num_items)
        negatives = negatives + (negatives >= batch.targets)
        negative_labels = torch.zeros_like(targets)
        negative_labels[:, -1] = negatives
        _, loss = model(batch.histories, targets, negative_labels)
    return loss


def sequential_ranks(name, model, batch):
    if name == "SASRec":
        hidden = model._encode(batch.histories)[:, -1, :]
        top_items = (hidden @ model.item_embedding.weight[1:].T).topk(BEAM).indices + 1
    else:
        top_items = model.predict(batch.histories, batch.timestamps, top_k=BEAM)
    return top_items


@torch.inference_mode()
def evaluate(rank, examples, batch_size):
    positions = []
    for start in range(0, len(examples.targets), batch_size):
        batch = examples.take(slice(start, start + batch_size))
        ranked = rank(batch)
        matches = ranked == batch.targets[:, None]
        hit, index = matches.max(dim=1)
        positions.append(torch.where(hit, index + 1, BEAM + 1))
    position = torch.cat(positions).cpu().numpy()
    result = {"users": len(position), "mrr": float(np.where(position <= BEAM, 1 / position, 0).mean())}
    for k in KS:
        hit = position <= k
        result[f"Recall@{k}"] = float(hit.mean())
        result[f"NDCG@{k}"] = float(np.where(hit, 1 / np.log2(position + 1), 0).mean())
    return result


def write_json(path, payload):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def train(args):
    output = args.output / args.model / args.domain
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    device = torch.device(args.device)
    catalog = SIDCatalog.load(ROOT / "artifacts" / "onerec" / "catalog.json")
    items, (training, valid, test) = read_examples(args.domain, catalog, args.model == "HSTU", device)
    if args.smoke:
        training = training.take(slice(0, BATCH * 2 + 1))
        valid = valid.take(slice(0, 24))
        test = test.take(slice(0, 24))

    if args.model == "TIGER":
        from tiger import prepare

        model, optimizer, loss, rank, tokenizer = prepare(args, items, device)
        eval_batch = 64
    else:
        model = sequential_model(args.model, len(items)).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, fused=device.type == "cuda")
        loss = lambda batch: sequential_loss(args.model, model, batch)
        rank = lambda batch: sequential_ranks(args.model, model, batch)
        tokenizer = None
        eval_batch = 256

    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    revision = subprocess.check_output(["git", "-C", str(UPSTREAM), "rev-parse", "HEAD"], text=True).strip()
    print(f"{args.model} {args.domain}: {len(training.targets):,} train prefixes, {len(items):,} items, "
          f"{len(test.targets):,} test users, {total:,} parameters, batch {BATCH}", flush=True)
    history = []
    best_score = (-1, -1)
    length = training.histories.ne(0).sum(dim=1)
    for epoch in range(1, (1 if args.smoke else EPOCHS) + 1):
        model.train()
        order = torch.randperm(len(training.targets), device=device)
        if args.model == "TIGER":
            # Bucket within shuffled groups to trim encoder padding without changing epoch coverage.
            order = torch.cat([group[length[group].argsort(stable=True)] for group in order.split(BATCH * 20)])
            batches = list(order.split(BATCH))
            # Keep short and long histories interleaved during optimization.
            order_batches = torch.randperm(len(batches)).tolist()
        else:
            batches = list(order.split(BATCH))
            order_batches = range(len(batches))
        loss_sum = torch.zeros((), device=device)
        epoch_started = time.monotonic()
        for step, batch_index in enumerate(order_batches, start=1):
            indices = batches[batch_index]
            batch = training.take(indices)
            optimizer.zero_grad(set_to_none=True)
            amp = device.type == "cuda" and args.model == "TIGER"
            with torch.autocast(device.type, torch.bfloat16, enabled=amp):
                batch_loss = loss(batch)
            batch_loss.backward()
            optimizer.step()
            loss_sum += batch_loss.detach() * len(indices)
            if step % 250 == 0:
                print(f"epoch {epoch} step {step}/{len(batches)} "
                      f"loss {batch_loss.item():.5f} ({time.monotonic() - epoch_started:.1f}s)", flush=True)
        train_loss = loss_sum.item() / len(training.targets)
        if not math.isfinite(train_loss):
            raise FloatingPointError(f"non-finite training loss at epoch {epoch}")
        model.eval()
        validation = evaluate(rank, valid, eval_batch)
        history.append({"epoch": epoch, "updates": len(batches), "train_loss": train_loss, "validation": validation})
        score = (validation["Recall@10"], validation["NDCG@10"])
        if score > best_score:
            best_score, best_epoch = score, epoch
        print(json.dumps(history[-1]), flush=True)

    torch.save(model.state_dict(), output / "final.pt")
    metrics = evaluate(rank, test, eval_batch)
    result = dict(model=args.model, domain=args.domain, genrec_revision=revision,
                  batch_size=BATCH, epochs=len(history), selected_epoch=len(history),
                  best_validation_epoch=best_epoch, seed=SEED,
                  max_history=HISTORY, parameters=total, trainable_parameters=trainable, catalog_items=len(items),
                  train_examples=len(training.targets), smoke=args.smoke, tokenizer=tokenizer,
                  training=history, test=metrics, wall_seconds=time.monotonic() - started)
    write_json(output / "metrics.json", result)
    print(f"Test {args.model} {args.domain} epoch {len(history)}: {json.dumps(metrics)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("SASRec", "HSTU", "TIGER"))
    parser.add_argument("domain", choices=DOMAINS)
    parser.add_argument("--output", type=Path, default=HERE / "runs")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--tiger-index-dir", type=Path, default=HERE / "tiger_indexes")
    parser.add_argument("--smoke", action="store_true")
    train(parser.parse_args())


if __name__ == "__main__":
    main()
