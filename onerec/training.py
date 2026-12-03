from __future__ import annotations

import json
import math
import os
import random
import shutil
import tempfile
import time
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader
from transformers import get_cosine_schedule_with_warmup


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(value: str) -> torch.device:
    if value == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(value)


@dataclass(frozen=True)
class DistributedContext:
    rank: int
    local_rank: int
    world_size: int
    device: torch.device

    @property
    def is_main(self) -> bool:
        return self.rank == 0


def setup_distributed(device_arg: str = "auto") -> DistributedContext:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size > 1:
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            device = torch.device("cuda", local_rank)
            backend = "nccl"
        else:
            device = torch.device("cpu")
            backend = "gloo"
        if not dist.is_initialized():
            dist.init_process_group(
                backend=backend,
                init_method="env://",
                device_id=device if device.type == "cuda" else None,
            )
    else:
        device = resolve_device(device_arg)
    return DistributedContext(rank, local_rank, world_size, device)


def cleanup_distributed() -> None:
    if dist.is_initialized():
        device_ids = [torch.cuda.current_device()] if torch.cuda.is_available() else None
        dist.barrier(device_ids=device_ids)
        dist.destroy_process_group()


def wrap_distributed(model, context: DistributedContext):
    if context.world_size == 1:
        return model
    kwargs = {"broadcast_buffers": False, "find_unused_parameters": False}
    if context.device.type == "cuda":
        kwargs.update(device_ids=[context.local_rank], output_device=context.local_rank)
    return DistributedDataParallel(model, **kwargs)


def unwrap_model(model):
    return model.module if isinstance(model, DistributedDataParallel) else model


def gradient_accumulation_steps(
    explicit_steps: int, global_batch_size: int, per_device_batch_size: int, world_size: int
) -> int:
    if explicit_steps > 0:
        return explicit_steps
    data_parallel_batch = per_device_batch_size * world_size
    if global_batch_size < data_parallel_batch:
        return 1
    if global_batch_size % data_parallel_batch:
        raise ValueError(
            f"global-batch-size ({global_batch_size}) must be divisible by "
            f"batch-size * world-size ({data_parallel_batch})"
        )
    return global_batch_size // data_parallel_batch


@torch.no_grad()
def evaluate_loss(model, loader: DataLoader, device: torch.device, max_batches: int = 0) -> float:
    was_training = model.training
    model.eval()
    network = unwrap_model(model)
    if max_batches and dist.is_initialized():
        max_batches = math.ceil(max_batches / dist.get_world_size())
    totals = torch.zeros(2, dtype=torch.float64, device=device)
    for step, batch in enumerate(loader):
        if max_batches and step >= max_batches:
            break
        batch = {key: value.to(device) for key, value in batch.items()}
        tokens = batch["labels"][:, 1:].ne(-100).sum()
        totals[0] += network(**batch).double() * tokens
        totals[1] += tokens
    if dist.is_initialized():
        dist.all_reduce(totals, op=dist.ReduceOp.SUM)
    model.train(was_training)
    return float(totals[0] / totals[1]) if totals[1] else float("nan")


def save_rolling_checkpoint(model, checkpoint: Path, metadata: dict) -> None:
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    prefix = f".{checkpoint.name}-"
    previous = None
    if checkpoint.is_symlink():
        previous = checkpoint.readlink()
        if previous.parent != Path(".") or not previous.name.startswith(prefix):
            raise ValueError(f"Unexpected rolling checkpoint target: {checkpoint} -> {previous}")
    elif checkpoint.exists():
        raise FileExistsError(f"Rolling checkpoint path already exists: {checkpoint}")

    staged = Path(tempfile.mkdtemp(prefix=prefix, dir=checkpoint.parent))
    try:
        model.save_trainable(staged, metadata=metadata)
        # Switch the directory link in one rename so weights and metadata publish together.
        pending_link = staged / ".publish"
        pending_link.symlink_to(staged.name, target_is_directory=True)
        pending_link.replace(checkpoint)
    except Exception:
        shutil.rmtree(staged, ignore_errors=True)
        raise
    if previous is not None:
        shutil.rmtree(checkpoint.parent / previous)


def train_model(
    model,
    train_loader: DataLoader,
    valid_loader: DataLoader,
    device: torch.device,
    output_dir: str | Path,
    epochs: int,
    learning_rate: float,
    weight_decay: float,
    gradient_accumulation: int,
    warmup_ratio: float,
    max_grad_norm: float,
    max_steps: int,
    eval_max_batches: int,
    checkpoint_metadata: dict,
    is_main: bool = True,
    initial_history: list[dict] | None = None,
    rolling_checkpoint: Path | None = None,
    optimizer_groups: list[dict] | None = None,
    evaluate_metrics: Callable | None = None,
    checkpoint_score: Callable | None = None,
    atomic_checkpoints: bool = False,
    checkpoint_every: int = 0,
    stop_requested: Callable[[], bool] | None = None,
) -> dict:
    """Train, optionally keeping a recovery checkpoint at optimizer-step boundaries."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(
        optimizer_groups if optimizer_groups is not None else parameters,
        lr=learning_rate, weight_decay=weight_decay, betas=(0.9, 0.95)
    )
    batches_per_epoch = len(train_loader)
    updates_per_epoch = math.ceil(batches_per_epoch / gradient_accumulation)
    total_steps = updates_per_epoch * epochs
    if max_steps:
        total_steps = min(total_steps, max_steps)
    warmup_steps = int(total_steps * warmup_ratio)
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    history = list(initial_history or [])
    initial_epoch = history[-1]["epoch"] if history else 0
    initial_step = history[-1]["step"] if history else 0
    global_step = initial_step
    final_step = initial_step + total_steps
    loss_name = "joint_objective" if checkpoint_metadata.get("alignment_mode") == "joint" else "loss"
    best_loss = float("inf")
    best_score = (float("inf"),)
    optimizer.zero_grad(set_to_none=True)
    start_time = time.perf_counter()
    stop = False
    interrupted = False
    stop_flag = torch.zeros((), dtype=torch.int32, device=device) if stop_requested else None
    model.train()
    for epoch in range(initial_epoch + 1, initial_epoch + epochs + 1):
        training_start = time.perf_counter()
        if hasattr(train_loader.sampler, "set_epoch"):
            train_loader.sampler.set_epoch(epoch)
        running_loss = 0.0
        micro_steps = 0
        epoch_totals = torch.zeros(2, dtype=torch.float64, device=device)
        for micro_step, batch in enumerate(train_loader, start=1):
            batch = {key: value.to(device) for key, value in batch.items()}
            should_update = micro_step % gradient_accumulation == 0 or micro_step == batches_per_epoch
            sync_context = (
                model.no_sync()
                if isinstance(model, DistributedDataParallel) and not should_update
                else nullcontext()
            )
            with sync_context:
                loss = model(**batch)
                window_start = (micro_step - 1) // gradient_accumulation * gradient_accumulation
                window_size = min(gradient_accumulation, batches_per_epoch - window_start)
                (loss / window_size).backward()
            if loss_name == "loss":
                tokens = batch["labels"][:, 1:].ne(-100).sum()
                epoch_totals[0] += loss.detach().double() * tokens
                epoch_totals[1] += tokens
            running_loss += float(loss.detach().cpu())
            micro_steps += 1
            if not should_update:
                continue
            clip_grad_norm_(parameters, max_grad_norm)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            global_step += 1
            if is_main and (global_step == initial_step + 1 or global_step % 20 == 0):
                elapsed = time.perf_counter() - start_time
                print(
                    f"epoch={epoch} step={global_step}/{final_step} "
                    f"{loss_name}={running_loss / micro_steps:.4f} "
                    f"lr={scheduler.get_last_lr()[0]:.3e} elapsed={elapsed:.0f}s",
                    flush=True,
                )
                running_loss = 0.0
                micro_steps = 0
            if stop_requested is not None:
                interrupted = stop_requested()
                if dist.is_initialized():
                    stop_flag.fill_(int(interrupted))
                    dist.all_reduce(stop_flag, op=dist.ReduceOp.MAX)
                    interrupted = bool(stop_flag.item())
            if is_main and (interrupted or (checkpoint_every and global_step % checkpoint_every == 0)):
                recovery = {"epoch": epoch, "step": global_step, "interrupted": interrupted}
                save_rolling_checkpoint(
                    unwrap_model(model), output_dir / "recovery",
                    {**checkpoint_metadata, "training_history": history, "recovery": recovery},
                )
                print(f"recovery_checkpoint epoch={epoch} step={global_step} interrupted={interrupted}", flush=True)
            if interrupted:
                break
            if max_steps and global_step >= final_step:
                stop = True
                break

        if interrupted or (rolling_checkpoint is not None and stop and micro_step < batches_per_epoch):
            break
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        validation_start = time.perf_counter()
        train_seconds = validation_start - training_start
        if evaluate_metrics is None:
            metrics = {"valid_loss": evaluate_loss(model, valid_loader, device, eval_max_batches)}
        else:
            metrics = evaluate_metrics(model, valid_loader, device, eval_max_batches)
        valid_loss = metrics["valid_loss"]
        validation_seconds = time.perf_counter() - validation_start
        if dist.is_initialized():
            durations = torch.tensor([train_seconds, validation_seconds], device=device, dtype=torch.float64)
            dist.all_reduce(durations, op=dist.ReduceOp.MAX)
            train_seconds, validation_seconds = durations.tolist()
        epoch_row = {
            "epoch": epoch,
            "step": global_step,
            **metrics,
            "train_seconds": round(train_seconds, 3),
            "validation_seconds": round(validation_seconds, 3),
        }
        if loss_name == "loss":
            if dist.is_initialized():
                dist.all_reduce(epoch_totals)
            epoch_row["train_loss"] = (epoch_totals[0] / epoch_totals[1]).item()
        history.append(epoch_row)
        best_loss = min(best_loss, valid_loss)
        score = checkpoint_score(metrics) if checkpoint_score else (valid_loss,)
        improved = score < best_score
        if improved:
            best_score = score
        if is_main:
            trainable_model = unwrap_model(model)
            metadata = {**checkpoint_metadata, "training_history": history}
            if rolling_checkpoint is not None:
                save_rolling_checkpoint(trainable_model, rolling_checkpoint, metadata)
            elif atomic_checkpoints:
                save_rolling_checkpoint(trainable_model, output_dir / "last", metadata)
                if improved:
                    save_rolling_checkpoint(trainable_model, output_dir / "best", metadata)
            else:
                trainable_model.save_trainable(output_dir / "last", metadata=metadata)
                if improved:
                    trainable_model.save_trainable(output_dir / "best", metadata=metadata)
            print(
                f"epoch={epoch} validation_loss={valid_loss:.4f} "
                f"train_seconds={train_seconds:.3f} validation_seconds={validation_seconds:.3f}",
                *(f"{key}={value:.5f}" for key, value in metrics.items()
                  if key != "valid_loss" and isinstance(value, (float, int))),
                flush=True,
            )
        if stop:
            break

    result = {"best_validation_loss": best_loss, "global_steps": global_step, "history": history}
    if interrupted:
        result.update(interrupted=True, best_validation_loss=best_loss if history else None)
    if initial_history:
        result["continuation_start_epoch"] = initial_epoch
    if is_main:
        with open(output_dir / "training_results.json", "w", encoding="utf-8") as handle:
            json.dump(result, handle, indent=2)
    return result
