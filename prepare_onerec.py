"""Build OneRec-style hierarchical semantic IDs shared by all three domains.

The textual feature for each product is the mean of its frozen Gemma token
embeddings. Residual MiniBatch K-Means then produces a multi-layer semantic ID.
Items with the same quantized tuple receive a final collision token, making the
mapping exactly reversible.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from sklearn.cluster import MiniBatchKMeans
from sklearn.random_projection import SparseRandomProjection
from transformers import AutoTokenizer

from onerec.catalog import DOMAINS, TokenLayout, item_text, load_metadata


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="gemma-3-270m-it")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--output-dir", default="artifacts/onerec")
    parser.add_argument("--num-layers", type=int, default=3)
    parser.add_argument("--codebook-size", type=int, default=256)
    parser.add_argument("--max-text-tokens", type=int, default=96)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--kmeans-batch-size", type=int, default=4096)
    parser.add_argument("--projection-dim", type=int, default=128)
    parser.add_argument("--kmeans-max-iter", type=int, default=30)
    parser.add_argument("--kmeans-n-init", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def find_embedding_tensor(model_dir: Path) -> np.ndarray:
    files = sorted(model_dir.glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"No safetensors checkpoint found under {model_dir}")
    keys = ("model.embed_tokens.weight", "model.model.embed_tokens.weight")
    for path in files:
        with safe_open(path, framework="pt", device="cpu") as handle:
            for key in keys:
                if key in handle.keys():
                    return handle.get_tensor(key).float().numpy()
    raise KeyError(f"Could not find an embedding tensor in {files}")


def make_text_features(
    records: list[dict], tokenizer, embeddings: np.ndarray, max_tokens: int, batch_size: int
) -> np.ndarray:
    features = np.empty((len(records), embeddings.shape[1]), dtype=np.float32)
    for start in range(0, len(records), batch_size):
        batch = records[start : start + batch_size]
        encoded = tokenizer(
            [item_text(row) for row in batch],
            add_special_tokens=False,
            truncation=True,
            max_length=max_tokens,
        )["input_ids"]
        for offset, token_ids in enumerate(encoded):
            token_ids = token_ids or [tokenizer.unk_token_id or tokenizer.eos_token_id]
            vector = embeddings[np.asarray(token_ids, dtype=np.int64)].mean(axis=0)
            norm = np.linalg.norm(vector)
            features[start + offset] = vector / max(norm, 1e-12)
        if start == 0 or (start // batch_size) % 20 == 0:
            print(f"Embedded {min(start + batch_size, len(records))}/{len(records)} items")
    return features


def residual_kmeans(features: np.ndarray, args: argparse.Namespace):
    residual = features.copy()
    all_codes = []
    all_centers = []
    for layer in range(args.num_layers):
        model = MiniBatchKMeans(
            n_clusters=args.codebook_size,
            random_state=args.seed + layer,
            batch_size=args.kmeans_batch_size,
            max_iter=args.kmeans_max_iter,
            n_init=args.kmeans_n_init,
            reassignment_ratio=0.01,
            verbose=0,
        )
        codes = model.fit_predict(residual).astype(np.int32)
        centers = model.cluster_centers_.astype(np.float32)
        residual -= centers[codes]
        all_codes.append(codes)
        all_centers.append(centers)
        mse = float(np.square(residual).sum(axis=1).mean())
        print(f"Residual K-Means layer {layer + 1}/{args.num_layers}: mse={mse:.6f}")
    return np.stack(all_codes, axis=1), np.stack(all_centers, axis=0)


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    model_dir = Path(args.model)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    metadata = load_metadata(args.data_dir, DOMAINS)
    records = [metadata[asin] for asin in sorted(metadata)]
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    embeddings = find_embedding_tensor(model_dir)
    base_vocab_size = int(embeddings.shape[0])
    if args.codebook_size > len(records):
        raise ValueError("codebook-size cannot exceed the catalog size")

    print(f"Building shared SIDs for {len(records)} unique items")
    features = make_text_features(
        records, tokenizer, embeddings, args.max_text_tokens, args.batch_size
    )
    projection = None
    if args.projection_dim and args.projection_dim < features.shape[1]:
        projector = SparseRandomProjection(
            n_components=args.projection_dim, density="auto", random_state=args.seed
        )
        features = projector.fit_transform(features).astype(np.float32)
        projection = projector.components_.toarray().astype(np.float32)
        norms = np.linalg.norm(features, axis=1, keepdims=True)
        features /= np.maximum(norms, 1e-12)
        print(f"Projected text features to {features.shape[1]} dimensions")
    codes, centers = residual_kmeans(features, args)

    collision_groups: dict[tuple[int, ...], list[int]] = defaultdict(list)
    for index, code_row in enumerate(codes.tolist()):
        collision_groups[tuple(code_row)].append(index)
    collision_index = np.zeros(len(records), dtype=np.int32)
    for indices in collision_groups.values():
        for rank, item_index in enumerate(indices):
            collision_index[item_index] = rank
    max_collision = max(len(indices) for indices in collision_groups.values())
    num_colliding = sum(len(group) for group in collision_groups.values() if len(group) > 1)

    layout = TokenLayout(
        base_vocab_size=base_vocab_size,
        num_layers=args.num_layers,
        codebook_size=args.codebook_size,
        max_collision=max_collision,
    )
    items = []
    for index, record in enumerate(records):
        items.append(
            {
                "asin": record["asin"],
                "domains": record["domains"],
                "text": item_text(record),
                "codes": codes[index].tolist(),
                "collision": int(collision_index[index]),
            }
        )
    payload = {
        "version": 1,
        "method": "mean_gemma_embedding+residual_minibatch_kmeans",
        "model": str(model_dir),
        "seed": args.seed,
        "layout": layout.to_dict(),
        "items": items,
    }
    with open(out_dir / "catalog.json", "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False)
    arrays = {"centers": centers}
    if projection is not None:
        arrays["projection"] = projection
    np.savez_compressed(out_dir / "rq_centroids.npz", **arrays)
    print(
        f"Wrote {out_dir / 'catalog.json'} with {layout.num_itemic_tokens} itemic tokens; "
        f"{num_colliding} items are in collision groups (max group={max_collision})."
    )


if __name__ == "__main__":
    main()
