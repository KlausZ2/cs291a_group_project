"""Recommendation SFT with itemic-only, LoRA, or full-parameter updates."""

from __future__ import annotations

import argparse
import json
import signal
from dataclasses import replace
from functools import partial
from itertools import islice, zip_longest
from pathlib import Path

from torch.utils.data import ConcatDataset, DataLoader, DistributedSampler
from transformers import AutoTokenizer

from onerec.catalog import DOMAINS, SIDCatalog
from onerec.data import CausalCollator, RecommendationDataset, load_keyword_item_ids
from onerec.modeling import ItemicCausalLM, LoRAConfig, read_adapter_config
from onerec.training import (
    cleanup_distributed,
    evaluate_loss,
    gradient_accumulation_steps,
    set_seed,
    setup_distributed,
    train_model,
    unwrap_model,
    wrap_distributed,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--alignment-checkpoint", default="outputs/alignment/best")
    parser.add_argument("--catalog", default="artifacts/onerec/catalog.json")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--keywords-dir", help="Directory with per-domain ASIN-to-keywords JSON files")
    parser.add_argument("--domains", nargs="+", default=list(DOMAINS), choices=DOMAINS)
    parser.add_argument("--output-dir", required=True)
    update_mode = parser.add_mutually_exclusive_group()
    update_mode.add_argument("--lora-rank", type=int, default=0)
    update_mode.add_argument("--full-finetune", action="store_true",
                             help="Update and save the full backbone and itemic embeddings")
    parser.add_argument("--lora-alpha", type=float, default=16.0)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--eval-batch-size", type=int, help="Per-device validation batch size (defaults to --batch-size)")
    parser.add_argument("--gradient-accumulation", type=int, default=0)
    parser.add_argument("--global-batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--max-history", type=int, default=20)
    parser.add_argument("--max-train-examples-per-domain", type=int, default=0)
    parser.add_argument("--max-valid-examples-per-domain", type=int, default=2000)
    parser.add_argument("--eval-max-batches", type=int, default=0,
                        help="Global validation batch budget across domains (0 evaluates all selected users)")
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--checkpoint-every", type=int, default=0,
                        help="Save recovery weights every N optimizer steps during full fine-tuning (0 disables)")
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dtype", default="auto", choices=("auto", "bfloat16", "float16", "float32"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.learning_rate is None:
        args.learning_rate = 2e-5 if args.full_finetune else 2e-4
    if args.eval_batch_size is None:
        args.eval_batch_size = args.batch_size
    if args.eval_batch_size < 1:
        parser.error("--eval-batch-size must be positive")
    if args.eval_max_batches < 0:
        parser.error("--eval-max-batches must be nonnegative")
    if args.checkpoint_every < 0 or (args.checkpoint_every and not args.full_finetune):
        parser.error("--checkpoint-every must be nonnegative and requires --full-finetune when enabled")
    return args


def validation_indices(dataset: ConcatDataset, limit: int, rank: int, world_size: int):
    indices = range(len(dataset))
    if 0 < limit < len(dataset):
        boundaries = [0, *dataset.cumulative_sizes]
        domains = [range(start, end) for start, end in zip(boundaries, boundaries[1:])]
        interleaved = (i for group in zip_longest(*domains) for i in group if i is not None)
        indices = list(islice(interleaved, limit))
    return indices[rank::world_size]


def evaluate_full_sft(
    model, valid_loader, device, max_batches, *, valid_sets, catalog, context, batch_size
):
    from evaluate_recommender import evaluate_rankings

    loss = evaluate_loss(model, valid_loader, device, max_batches)
    network = unwrap_model(model)
    was_training = network.training
    network.eval()
    try:
        ranking = evaluate_rankings(
            network, valid_sets, catalog, context, (5, 10, 20), 20, batch_size
        )
    finally:
        network.train(was_training)
    return {
        "valid_loss": loss,
        "valid_recall_at_10": ranking["macro"]["Recall@10"],
        "valid_ndcg_at_10": ranking["macro"]["NDCG@10"],
        "valid_mrr": ranking["macro"]["mrr"],
        "validation_ranking": ranking,
    }


def full_sft_checkpoint_score(metrics):
    return (-metrics["valid_recall_at_10"], -metrics["valid_ndcg_at_10"], metrics["valid_loss"])


def main() -> None:
    args = parse_args()
    stop_signal = False

    def request_stop(signum, _frame):
        nonlocal stop_signal
        stop_signal = True

    if args.full_finetune:
        signal.signal(signal.SIGINT, request_stop)
        signal.signal(signal.SIGTERM, request_stop)
    set_seed(args.seed)
    context = setup_distributed(args.device)
    stop_file = Path(args.output_dir) / "STOP"

    def stop_requested():
        return stop_signal or (context.is_main and stop_file.is_file())

    device = context.device
    catalog = SIDCatalog.load(args.catalog)
    aligned_config = read_adapter_config(args.alignment_checkpoint)
    if args.full_finetune and aligned_config.get("stage") != "itemic_text_alignment":
        raise ValueError("--full-finetune expects an itemic-text alignment checkpoint")
    model_path = aligned_config["base_model"]
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    collator = CausalCollator(tokenizer.pad_token_id)
    train_sets, valid_sets = [], []
    for domain in args.domains:
        keyword_item_ids = (
            load_keyword_item_ids(args.keywords_dir, domain, catalog, tokenizer)
            if args.keywords_dir else None
        )
        train_sets.append(
            RecommendationDataset(
                args.data_dir,
                domain,
                "train",
                catalog,
                tokenizer,
                max_history=args.max_history,
                max_examples=args.max_train_examples_per_domain,
                seed=args.seed,
                keyword_item_ids=keyword_item_ids,
            )
        )
        valid_sets.append(
            RecommendationDataset(
                args.data_dir,
                domain,
                "valid",
                catalog,
                tokenizer,
                max_history=args.max_history,
                max_examples=args.max_valid_examples_per_domain,
                seed=args.seed,
                keyword_item_ids=keyword_item_ids,
            )
        )
    train_data, valid_data = ConcatDataset(train_sets), ConcatDataset(valid_sets)
    train_sampler = (
        DistributedSampler(
            train_data,
            num_replicas=context.world_size,
            rank=context.rank,
            shuffle=True,
            seed=args.seed,
        )
        if context.world_size > 1
        else None
    )
    valid_sampler = validation_indices(
        valid_data, args.eval_max_batches * args.eval_batch_size, context.rank, context.world_size
    )
    train_loader = DataLoader(
        train_data,
        batch_size=args.batch_size,
        shuffle=train_sampler is None,
        sampler=train_sampler,
        collate_fn=collator,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    valid_loader = DataLoader(
        valid_data,
        batch_size=args.eval_batch_size,
        shuffle=False,
        sampler=valid_sampler,
        collate_fn=collator,
        num_workers=args.num_workers,
    )
    lora = LoRAConfig(
        rank=args.lora_rank, alpha=args.lora_alpha, dropout=args.lora_dropout
    )
    aligned_lora = LoRAConfig.from_dict(aligned_config.get("lora"))
    if aligned_lora.rank:
        if args.lora_rank and (args.lora_rank != aligned_lora.rank or args.lora_alpha != aligned_lora.alpha):
            raise ValueError(
                f"To continue training the alignment adapters, use --lora-rank {aligned_lora.rank} "
                f"--lora-alpha {aligned_lora.alpha}. Use --lora-rank 0 to keep them frozen."
            )
        lora = replace(aligned_lora, dropout=args.lora_dropout if args.lora_rank else 0.0)
    model = ItemicCausalLM(
        model_path,
        catalog.layout.num_itemic_tokens,
        lora_config=lora,
        dtype="float32" if args.full_finetune and args.dtype == "auto" else args.dtype,
        seed=args.seed,
    )
    model.load_trainable(args.alignment_checkpoint)
    if args.full_finetune:
        model.enable_full_finetuning()
    elif aligned_lora.rank and not args.lora_rank:
        # The embedding-only SFT branch must retain the adapted alignment function.
        model.base_model.requires_grad_(False)
    model.to(device)
    summary = model.trainable_parameter_summary()
    mode = "full_finetune" if args.full_finetune else ("lora" if args.lora_rank else "embedding_only")
    accumulation = gradient_accumulation_steps(
        args.gradient_accumulation,
        args.global_batch_size,
        args.batch_size,
        context.world_size,
    )
    if context.is_main:
        print(
            f"mode={mode} world_size={context.world_size} device={device} "
            f"gradient_accumulation={accumulation} train_examples={len(train_data)} "
            f"valid_examples={len(valid_data)} trainable_parameters={json.dumps(summary)}"
        )
    model = wrap_distributed(model, context)

    validation_metrics = partial(
        evaluate_full_sft, valid_sets=valid_sets, catalog=catalog, context=context,
        batch_size=args.eval_batch_size,
    )
    train_model(
        model=model,
        train_loader=train_loader,
        valid_loader=valid_loader,
        device=device,
        output_dir=args.output_dir,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        gradient_accumulation=accumulation,
        warmup_ratio=args.warmup_ratio,
        max_grad_norm=args.max_grad_norm,
        max_steps=args.max_steps,
        eval_max_batches=0,  # The sampler applies the global budget before sharding.
        checkpoint_metadata={
            "stage": "recommendation_sft",
            "mode": mode,
            "catalog": args.catalog,
            "alignment_checkpoint": args.alignment_checkpoint,
            "original_weights_modified": False,
            "trainable_parameters": summary,
            "world_size": context.world_size,
            "effective_global_batch_size": args.batch_size * context.world_size * accumulation,
            "arguments": vars(args),
        },
        is_main=context.is_main,
        evaluate_metrics=validation_metrics if args.full_finetune else None,
        checkpoint_score=full_sft_checkpoint_score if args.full_finetune else None,
        atomic_checkpoints=args.full_finetune,
        checkpoint_every=args.checkpoint_every,
        stop_requested=stop_requested if args.full_finetune else None,
    )
    cleanup_distributed()


if __name__ == "__main__":
    main()
