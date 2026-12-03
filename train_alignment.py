"""Stage 1 itemic/text alignment with optional joint Gemma adaptation."""

from __future__ import annotations

import argparse
import math
import random
from pathlib import Path

from torch.utils.data import DataLoader, DistributedSampler
from transformers import AutoTokenizer

from onerec.alignment import JointAlignmentModel, evaluate_alignment
from onerec.catalog import SIDCatalog
from onerec.data import AlignmentDataset, CausalCollator
from onerec.modeling import ItemicCausalLM, LoRAConfig, read_adapter_config
from onerec.training import (
    cleanup_distributed,
    gradient_accumulation_steps,
    set_seed,
    setup_distributed,
    train_model,
    wrap_distributed,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="gemma-3-270m-it")
    parser.add_argument("--catalog", default="artifacts/onerec/catalog.json")
    parser.add_argument("--output-dir", default="outputs/alignment")
    parser.add_argument(
        "--rolling-checkpoint",
        help="Publish only the most recent completed epoch at this checkpoint path",
    )
    parser.add_argument("--epochs", type=int, default=2, help="Number of epochs to run")
    initialization = parser.add_mutually_exclusive_group()
    initialization.add_argument(
        "--continue-from",
        help="Start from a saved alignment checkpoint with a new optimizer and schedule",
    )
    initialization.add_argument(
        "--joint-from", help="Start a new joint SID and Gemma LoRA experiment from this checkpoint",
    )
    parser.add_argument("--lora-rank", type=int, help="Joint adapter rank (default 8, or 0 for a control)")
    parser.add_argument("--lora-learning-rate", type=float, default=2e-4)
    parser.add_argument("--code-loss-weight", type=float, default=0.1)
    parser.add_argument(
        "--no-gradient-checkpointing", action="store_true",
        help="Keep activations in memory to avoid recomputing them during backward",
    )
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation", type=int, default=0)
    parser.add_argument("--global-batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, help="Peak learning rate of the SID rows")
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--max-caption-tokens", type=int, default=64)
    parser.add_argument("--validation-fraction", type=float, default=0.02)
    parser.add_argument("--eval-max-batches", type=int, default=0, help="0 evaluates the full holdout")
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dtype", default="auto", choices=("auto", "bfloat16", "float16", "float32"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.learning_rate is None:
        args.learning_rate = 1e-4 if args.joint_from else 1e-3
    if args.epochs < 1:
        parser.error("--epochs must be at least 1")
    if args.lora_rank is not None and (not args.joint_from or args.lora_rank < 0):
        parser.error("--lora-rank requires --joint-from and a nonnegative rank")
    if args.joint_from and (not math.isfinite(args.code_loss_weight) or args.code_loss_weight < 0):
        parser.error("--code-loss-weight must be nonnegative and finite")
    if args.joint_from and (not math.isfinite(args.lora_learning_rate) or args.lora_learning_rate <= 0):
        parser.error("--lora-learning-rate must be positive and finite")
    return args


def main() -> None:
    args = parse_args()
    initial_history = None
    continuation_metadata = {}
    source = args.joint_from or args.continue_from
    lora = LoRAConfig(rank=0)
    if source:
        output = Path(args.output_dir)
        if output.resolve() == Path(source).resolve() or any(
            (output / name).exists() for name in ("best", "last", "training_results.json")
        ):
            raise ValueError("Use a separate output directory without checkpoints")
        if args.rolling_checkpoint and Path(args.rolling_checkpoint).resolve() == Path(source).resolve():
            raise ValueError("The rolling checkpoint must be separate from the source checkpoint")
        config = read_adapter_config(source)
        if config.get("stage") != "itemic_text_alignment":
            raise ValueError("Expected an itemic/text alignment checkpoint")
        source_lora = LoRAConfig.from_dict(config.get("lora"))
        if args.continue_from and source_lora.rank:
            raise ValueError("Use --joint-from for an alignment checkpoint containing LoRA")
        for key in ("base_model", "catalog"):
            current = args.model if key == "base_model" else args.catalog
            if Path(config[key]).resolve() != Path(current).resolve():
                raise ValueError(f"{key} must match the alignment checkpoint")
        for key in ("seed", "validation_fraction", "max_caption_tokens"):
            if config["arguments"][key] != getattr(args, key):
                raise ValueError(f"--{key.replace('_', '-')} must match the alignment checkpoint")
        source_history = config.get("training_history")
        if not source_history:
            raise ValueError("The alignment checkpoint has no prior epoch history")
        source_epoch = source_history[-1]["epoch"]
        if args.joint_from:
            rank = args.lora_rank if args.lora_rank is not None else (source_lora.rank or 8)
            if source_lora.rank and source_lora.rank != rank:
                raise ValueError(f"Source LoRA adapters require --lora-rank {source_lora.rank}")
            lora = source_lora if source_lora.rank else LoRAConfig(rank=rank, alpha=16)
            continuation_metadata = {
                "alignment_mode": "joint", "initialized_from": source, "source_epoch": source_epoch,
            }
        else:
            initial_history = source_history
            continuation_metadata = {"continued_from": source, "continuation_start_epoch": source_epoch}
    set_seed(args.seed)
    context = setup_distributed(args.device)
    device = context.device
    catalog = SIDCatalog.load(args.catalog)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    indices = list(range(len(catalog.items)))
    random.Random(args.seed).shuffle(indices)
    valid_size = max(1, int(len(indices) * args.validation_fraction))
    valid_indices, train_indices = indices[:valid_size], indices[valid_size:]
    train_data = AlignmentDataset(
        catalog, tokenizer, train_indices, max_caption_tokens=args.max_caption_tokens
    )
    valid_data = AlignmentDataset(
        catalog, tokenizer, valid_indices, max_caption_tokens=args.max_caption_tokens
    )
    collator = CausalCollator(tokenizer.pad_token_id)
    train_sampler = (
        DistributedSampler(
            train_data,
            num_replicas=context.world_size,
            rank=context.rank,
            shuffle=True,
            seed=args.seed,
        )
        if context.world_size > 1 or args.joint_from
        else None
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
    valid_sampler = range(context.rank, len(valid_data), context.world_size)
    valid_loader = DataLoader(
        valid_data,
        batch_size=args.batch_size,
        shuffle=False,
        sampler=valid_sampler,
        collate_fn=collator,
        num_workers=args.num_workers,
    )
    model_kwargs = dict(
        lora_config=lora, dtype=args.dtype, seed=args.seed,
        gradient_checkpointing=not args.no_gradient_checkpointing,
    )
    if args.joint_from:
        model = JointAlignmentModel(args.model, catalog.layout, args.code_loss_weight, **model_kwargs)
    else:
        model = ItemicCausalLM(args.model, catalog.layout.num_itemic_tokens, **model_kwargs)
    if source:
        model.load_trainable(source)
    model.to(device)
    summary = model.trainable_parameter_summary()
    optimizer_groups = None
    if args.joint_from:
        adapters = [p for p in model.base_model.parameters() if p.requires_grad]
        optimizer_groups = [{"params": [model.item_embeddings], "lr": args.learning_rate}]
        if adapters:
            optimizer_groups.append({"params": adapters, "lr": args.lora_learning_rate})
    else:
        assert summary["trainable"] == catalog.layout.num_itemic_tokens * model.hidden_size
    accumulation = gradient_accumulation_steps(
        args.gradient_accumulation,
        args.global_batch_size,
        args.batch_size,
        context.world_size,
    )
    if context.is_main:
        print(
            f"world_size={context.world_size} device={device} "
            f"gradient_accumulation={accumulation} trainable_parameters={summary}"
        )
    model = wrap_distributed(model, context)
    if args.joint_from:
        baseline = evaluate_alignment(model, valid_loader, device, args.eval_max_batches)
        continuation_metadata["validation_before_training"] = baseline
        if context.is_main:
            print(
                f"source_epoch={source_epoch} before_training",
                *(f"{key}={value:.5f}" for key, value in baseline.items()), flush=True,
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
        eval_max_batches=args.eval_max_batches,
        checkpoint_metadata={
            "stage": "itemic_text_alignment",
            "catalog": args.catalog,
            "original_weights_modified": False,
            "world_size": context.world_size,
            "effective_global_batch_size": args.batch_size * context.world_size * accumulation,
            "arguments": vars(args),
            **continuation_metadata,
        },
        is_main=context.is_main,
        initial_history=initial_history,
        rolling_checkpoint=Path(args.rolling_checkpoint) if args.rolling_checkpoint else None,
        optimizer_groups=optimizer_groups,
        evaluate_metrics=evaluate_alignment,
    )
    cleanup_distributed()


if __name__ == "__main__":
    main()
