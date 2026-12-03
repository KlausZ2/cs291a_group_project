"""Fit TIGER's RQ-VAE tokenizer on each domain's catalog metadata."""

import argparse
import ast
import gzip
import json
import re
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

from run import BATCH, CODEBOOK, DOMAINS, HERE, ROOT, SEED, SIDCatalog, write_json

import numpy as np
import torch

from genrec.models import QuantizeForwardMode, RqVae
from prepare_onerec import residual_kmeans
from sentence_transformers import SentenceTransformer

ENCODER_REVISION = "92e07434e0b0e93b36dd780c47c9b48d32fbcdaa"
TOKENIZER_EPOCHS = 5
TOKENIZER_LR = 1e-4
ASIN = re.compile(r"""^\{['"]asin['"]:\s*['"]([^'"]+)""")


def item_texts(domain, items):
    pending = set(items)
    texts = {}
    with gzip.open(ROOT / "data" / f"meta_{domain}.json.gz", "rt", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            match = ASIN.match(line)
            if match and match[1] not in pending:
                continue
            try:
                row = ast.literal_eval(line)
            except (ValueError, SyntaxError):
                continue
            asin = row["asin"]
            if asin in pending:
                texts[asin] = "\n".join(
                    f"{label}: {row.get(field, '')}"
                    for label, field in (("title", "title"), ("price", "price"),
                                         ("brand", "brand"), ("category", "categories"))
                )
                pending.remove(asin)
                if not pending:
                    break
    if pending:
        raise ValueError(f"No {domain} raw metadata found for {len(pending)} catalog items")
    return [texts[asin] for asin in items]


@torch.no_grad()
def fit_codebooks(model, features):
    latents = model.encode(features).cpu().numpy()
    _, centroids = residual_kmeans(latents, SimpleNamespace(
        num_layers=3, codebook_size=CODEBOOK, seed=SEED,
        kmeans_batch_size=1024, kmeans_max_iter=30, kmeans_n_init=3,
    ))
    for layer, centers in zip(model.layers, centroids):
        layer.embedding.weight.copy_(torch.from_numpy(centers))


def train(args):
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    device = torch.device(args.device)
    catalog = SIDCatalog.load(ROOT / "artifacts" / "onerec" / "catalog.json")
    items = [row["asin"] for row in catalog.domain_items[args.domain]]
    args.output.mkdir(parents=True, exist_ok=True)
    embedding_dir = args.embeddings_dir or args.output
    embedding_dir.mkdir(parents=True, exist_ok=True)
    embedding_path = embedding_dir / f"{args.domain}_embeddings.pt"
    if embedding_path.exists():
        features = torch.load(embedding_path, map_location=device, weights_only=True)
    else:
        texts = item_texts(args.domain, items)
        encoder = SentenceTransformer(
            str(args.encoder), device=str(device), local_files_only=True,
            model_kwargs={"torch_dtype": torch.float16} if device.type == "cuda" else {},
        )
        print(f"Encoding {len(texts):,} catalog items with Sentence-T5 XL", flush=True)
        features = encoder.encode(texts, batch_size=BATCH, show_progress_bar=False,
                                  convert_to_tensor=True, normalize_embeddings=True).float()
        torch.save(features.cpu(), embedding_path)
        del encoder

    # Keep the latent spread large enough for the short RQ-VAE schedule.
    features = features - features.mean(dim=0, keepdim=True)
    features = 0.1 * features / features.square().mean().sqrt()
    model = RqVae(
        input_dim=features.shape[1], embed_dim=32, hidden_dims=[512, 256, 128],
        codebook_size=CODEBOOK, n_layers=3, n_cat_features=0, commitment_weight=0.25,
        codebook_mode=QuantizeForwardMode.STE, codebook_last_layer_mode=QuantizeForwardMode.STE,
        mlp_activation="relu", mlp_bias=True, mlp_weight_init="xavier_normal",
        decoder_normalize=False, codebook_kmeans_init=False,
    ).to(device)
    eager_forward = model.forward.__wrapped__
    # The paper's Adagrad schedule collapsed the codebooks at the matched batch of 192.
    optimizer = torch.optim.AdamW(model.parameters(), lr=TOKENIZER_LR, weight_decay=0)
    fit_codebooks(model, features)
    code_usage = []
    for epoch in range(1, TOKENIZER_EPOCHS + 1):
        model.train()
        total_loss = torch.zeros((), device=device)
        for indices in torch.randperm(len(items), device=device).split(BATCH):
            optimizer.zero_grad(set_to_none=True)
            loss = eager_forward(model, features[indices], 0.001).loss
            loss.backward()
            optimizer.step()
            total_loss += loss.detach() * len(indices)
        model.eval()
        with torch.inference_mode():
            codes = torch.cat([model.get_semantic_ids(batch).sem_ids for batch in features.split(1024)])
        usage = [int(codes[:, i].unique().numel()) for i in range(codes.shape[1])]
        code_usage.append(usage)
        print(f"RQ-VAE {args.domain} epoch {epoch}: loss {total_loss.item() / len(items):.5f}, "
              f"code usage {usage}/{CODEBOOK}", flush=True)

    # Refit the quantizers on the trained encoder's latents before freezing IDs.
    # This restores codes that the encoder drifted away from in only five epochs.
    fit_codebooks(model, features)
    with torch.inference_mode():
        codes = torch.cat([model.get_semantic_ids(batch).sem_ids for batch in features.split(1024)])
    final_usage = [int(codes[:, i].unique().numel()) for i in range(codes.shape[1])]
    print(f"RQ-VAE {args.domain} frozen index code usage {final_usage}/{CODEBOOK}", flush=True)
    collisions = Counter()
    index = {}
    for asin, codes_row in zip(items, codes.cpu().tolist()):
        key = tuple(codes_row)
        index[asin] = [*codes_row, collisions[key]]
        collisions[key] += 1
    if max(collisions.values()) > CODEBOOK:
        raise ValueError("More than 256 items share an RQ-VAE code tuple")
    torch.save(model.state_dict(), args.output / f"{args.domain}_rqvae.pt")
    write_json(args.output / f"{args.domain}.json", {
        "encoder": "sentence-transformers/sentence-t5-xl", "encoder_revision": ENCODER_REVISION,
        "batch_size": BATCH, "epochs": TOKENIZER_EPOCHS, "optimizer": "AdamW",
        "learning_rate": TOKENIZER_LR, "feature_scaling": "centered, global RMS 0.1",
        "code_usage_by_epoch": code_usage, "final_code_usage": final_usage,
        "codebook_fit": "residual mini-batch k-means on catalog encoder latents before and after training",
        "largest_collision_group": max(collisions.values()), "item_codes": index,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("domain", choices=DOMAINS)
    parser.add_argument("--encoder", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=HERE / "tiger_indexes")
    parser.add_argument("--embeddings-dir", type=Path)
    parser.add_argument("--device", default="cuda")
    train(parser.parse_args())
