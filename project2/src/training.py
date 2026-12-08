
"""Reusable training, validation and checkpoint utilities for ART BERT."""

import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def autocast_context(device: torch.device):
    """BF16 on supported CUDA GPUs; otherwise FP32."""
    enabled = (
        device.type == "cuda"
        and torch.cuda.is_bf16_supported()
    )

    return torch.autocast(
        device_type=device.type,
        dtype=torch.bfloat16,
        enabled=enabled,
    )


def train_one_epoch(
    model,
    loader,
    optimizer,
    device,
    *,
    accumulation_steps=1,
    max_grad_norm=1.0,
    run=None,
    optimizer_step=0,
    scheduler=None,
):
    if len(loader) == 0:
        raise ValueError("Training DataLoader is empty")

    if accumulation_steps < 1:
        raise ValueError("accumulation_steps must be >= 1")

    model.train()
    loss_fn = nn.CrossEntropyLoss()
    optimizer.zero_grad(set_to_none=True)

    total_loss = 0.0
    correct = 0
    count = 0
    pending_samples = 0

    for index, batch in enumerate(loader):
        ids = batch["input_ids"].to(device)
        mask = batch["attention_mask"].to(device)
        targets = batch["labels"].to(device)
        n = targets.size(0)

        with autocast_context(device):
            logits = model(ids, mask)

            if logits.shape != (n, 2):
                raise ValueError(
                    f"Expected [{n}, 2] logits, "
                    f"got {tuple(logits.shape)}"
                )

            loss = loss_fn(logits.float(), targets)

        if not torch.isfinite(loss):
            raise FloatingPointError(
                f"Non-finite training loss at batch {index}"
            )

        # Sample-weighted gradient accumulation.
        (loss * n).backward()
        pending_samples += n

        total_loss += loss.item() * n
        correct += (
            logits.detach().argmax(dim=1) == targets
        ).sum().item()
        count += n

        update_now = (
            (index + 1) % accumulation_steps == 0
            or (index + 1) == len(loader)
        )

        if update_now:
            # Normalize accumulated gradients.
            for parameter in model.parameters():
                if parameter.grad is not None:
                    parameter.grad.div_(pending_samples)

            # Returns gradient norm before clipping.
            grad_norm = nn.utils.clip_grad_norm_(
                model.parameters(),
                max_grad_norm,
            )

            if not torch.isfinite(grad_norm):
                raise FloatingPointError(
                    "Non-finite gradient norm"
                )

            lr = optimizer.param_groups[0]["lr"]

            optimizer.step()

            if scheduler is not None:
                scheduler.step()

            optimizer.zero_grad(set_to_none=True)
            pending_samples = 0
            optimizer_step += 1

            if run is not None:
                run.log({
                    "optimizer_step": optimizer_step,
                    "train/learning_rate": lr,
                    "train/grad_norm": float(grad_norm),
                })

    return {
        "loss": total_loss / count,
        "accuracy": correct / count,
    }, optimizer_step


@torch.inference_mode()
def evaluate(model, loader, device):
    """Evaluate ART; class 0 = H1, class 1 = H2."""

    if len(loader) == 0:
        raise ValueError("Evaluation DataLoader is empty")

    model.eval()
    loss_fn = nn.CrossEntropyLoss()

    total_loss = 0.0
    confidence_sum = 0.0
    count = 0

    # Rows: true labels; columns: predicted labels.
    confusion = torch.zeros(2, 2, dtype=torch.long)

    for batch in loader:
        ids = batch["input_ids"].to(device)
        mask = batch["attention_mask"].to(device)
        targets = batch["labels"].to(device)

        n = targets.size(0)

        with autocast_context(device):
            logits = model(ids, mask)
            loss = loss_fn(logits.float(), targets)

        if not torch.isfinite(loss):
            raise FloatingPointError(
                "Non-finite evaluation loss"
            )

        predictions = logits.argmax(dim=1)

        confusion += torch.bincount(
            (
                targets.cpu() * 2
                + predictions.cpu()
            ).long(),
            minlength=4,
        ).reshape(2, 2)

        probabilities = torch.softmax(
            logits.float(),
            dim=1,
        )

        confidence_sum += (
            probabilities.max(dim=1).values.sum().item()
        )

        total_loss += loss.item() * n
        count += n

    recalls = []
    f1_scores = []

    for cls in (0, 1):
        tp = confusion[cls, cls].item()
        support = confusion[cls, :].sum().item()
        predicted = confusion[:, cls].sum().item()

        recall = tp / support if support else 0.0

        denominator = support + predicted
        f1 = (
            2 * tp / denominator
            if denominator else 0.0
        )

        recalls.append(recall)
        f1_scores.append(f1)

    return {
        "loss": total_loss / count,
        "accuracy": confusion.diag().sum().item() / count,
        "macro_f1": sum(f1_scores) / 2,
        "recall_h1": recalls[0],
        "recall_h2": recalls[1],
        "pred_h1_rate": (
            confusion[:, 0].sum().item() / count
        ),
        "mean_confidence": confidence_sum / count,
        "confusion_matrix": confusion.tolist(),
    }


def setup_wandb_metrics(run):
    if run is None:
        return

    run.define_metric("epoch")
    run.define_metric("optimizer_step")

    # Epoch-level metrics.
    epoch_metrics = (
        "train/loss",
        "train/accuracy",
        "train/eval_loss",
        "train/eval_accuracy",
        "val/loss",
        "val/accuracy",
        "val/macro_f1",
        "val/recall_h1",
        "val/recall_h2",
        "val/pred_h1_rate",
        "val/mean_confidence",
        "diagnostics/accuracy_gap",
        "system/epoch_seconds",
    )

    for name in epoch_metrics:
        run.define_metric(
            name,
            step_metric="epoch",
        )

    # Optimizer-update metrics.
    for name in (
        "train/learning_rate",
        "train/grad_norm",
    ):
        run.define_metric(
            name,
            step_metric="optimizer_step",
        )


def fit(
    model,
    train_loader,
    val_loader,
    optimizer,
    device,
    *,
    epochs,
    checkpoint_path,
    train_eval_loader=None,
    patience=3,
    min_delta=0.0,
    accumulation_steps=1,
    max_grad_norm=1.0,
    run=None,
    scheduler=None,
    print_every=1,
    selection_metric="loss",
):
    """
    Train, validate, checkpoint and early-stop an ART model.

    selection_metric="loss":
        Select the lowest validation loss.

    selection_metric="accuracy":
        Select the highest validation accuracy.
        Break accuracy ties using lower validation loss.

    Returns the model with the selected checkpoint restored.

    The default remains "loss" for compatibility with
    previous experiments.
    """

    # -------------------------------------------------------
    # 1. Validate settings
    # -------------------------------------------------------

    if epochs < 1:
        raise ValueError("epochs must be >= 1")

    if patience is not None and patience < 1:
        raise ValueError(
            "patience must be positive or None"
        )

    if min_delta < 0:
        raise ValueError("min_delta must be >= 0")

    if print_every < 1:
        raise ValueError("print_every must be >= 1")

    if selection_metric not in ("loss", "accuracy"):
        raise ValueError(
            "selection_metric must be 'loss' or 'accuracy'"
        )

    device = torch.device(device)
    model.to(device)

    checkpoint_path = Path(checkpoint_path)
    checkpoint_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    if train_eval_loader is None:
        train_eval_loader = train_loader

    # -------------------------------------------------------
    # 2. W&B setup
    # -------------------------------------------------------

    setup_wandb_metrics(run)

    if run is not None:

        # NEW: Automatically record the actual selection
        # criterion in the experiment configuration.
        run.config.update(
            {
                "checkpoint_selection_metric":
                    selection_metric,
            },
            allow_val_change=True,
        )

        run.summary["selection/metric"] = (
            f"val/{selection_metric}"
        )
        run.summary["selection/min_delta"] = min_delta

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    # -------------------------------------------------------
    # 3. Checkpoint tracking
    # -------------------------------------------------------

    # Metrics associated with the selected checkpoint.
    best_loss = math.inf
    best_accuracy = None
    best_epoch = None

    # NEW: Track absolute observed best values separately.
    # These may belong to different epochs.
    observed_min_loss = math.inf
    observed_max_accuracy = -math.inf

    epochs_without_improvement = 0
    optimizer_step = 0
    history = []

    # -------------------------------------------------------
    # 4. Training loop
    # -------------------------------------------------------

    for epoch in range(1, epochs + 1):

        start = time.perf_counter()

        train, optimizer_step = train_one_epoch(
            model,
            train_loader,
            optimizer,
            device,
            accumulation_steps=accumulation_steps,
            max_grad_norm=max_grad_norm,
            run=run,
            optimizer_step=optimizer_step,
            scheduler=scheduler,
        )

        # Training-set evaluation in evaluation mode.
        train_eval = evaluate(
            model,
            train_eval_loader,
            device,
        )

        # Official validation set.
        val = evaluate(
            model,
            val_loader,
            device,
        )

        if device.type == "cuda":
            torch.cuda.synchronize(device)

        elapsed = time.perf_counter() - start

        # ---------------------------------------------------
        # 5. Track observed metrics
        # ---------------------------------------------------

        observed_min_loss = min(
            observed_min_loss,
            val["loss"],
        )

        observed_max_accuracy = max(
            observed_max_accuracy,
            val["accuracy"],
        )

        # ---------------------------------------------------
        # 6. Check for improvement
        # ---------------------------------------------------

        if selection_metric == "loss":

            improved = (
                val["loss"] < best_loss - min_delta
            )

        else:

            # Primary criterion: validation accuracy.
            accuracy_improved = (
                best_accuracy is None
                or val["accuracy"] > best_accuracy + min_delta
            )

            # Tie-breaker: lower validation loss.
            accuracy_tied_with_lower_loss = (
                best_accuracy is not None
                and val["accuracy"] == best_accuracy
                and val["loss"] < best_loss
            )

            improved = (
                accuracy_improved
                or accuracy_tied_with_lower_loss
            )

        # ---------------------------------------------------
        # 7. Save selected checkpoint
        # ---------------------------------------------------

        if improved:

            best_loss = val["loss"]
            best_accuracy = val["accuracy"]
            best_epoch = epoch

            epochs_without_improvement = 0

            torch.save(
                {
                    "epoch": best_epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict":
                        optimizer.state_dict(),
                    "val_loss": best_loss,
                    "val_accuracy": best_accuracy,
                    "selection_metric": selection_metric,
                },
                checkpoint_path,
            )

            if run is not None:

                # Existing metric names for compatibility.
                # These refer to the selected checkpoint.
                run.summary["best/val_loss"] = best_loss
                run.summary["best/val_accuracy"] = (
                    best_accuracy
                )
                run.summary["best/epoch"] = best_epoch

                # NEW: Explicitly named selected metrics.
                run.summary["selected/val_loss"] = best_loss
                run.summary["selected/val_accuracy"] = (
                    best_accuracy
                )
                run.summary["selected/epoch"] = best_epoch

        else:
            epochs_without_improvement += 1

        # ---------------------------------------------------
        # 8. Log training and validation metrics
        # ---------------------------------------------------

        metrics = {
            "epoch": epoch,

            "train/loss": train["loss"],
            "train/accuracy": train["accuracy"],

            "train/eval_loss": train_eval["loss"],
            "train/eval_accuracy": train_eval["accuracy"],

            "val/loss": val["loss"],
            "val/accuracy": val["accuracy"],
            "val/macro_f1": val["macro_f1"],
            "val/recall_h1": val["recall_h1"],
            "val/recall_h2": val["recall_h2"],
            "val/pred_h1_rate": val["pred_h1_rate"],
            "val/mean_confidence": val["mean_confidence"],

            "diagnostics/accuracy_gap": (
                train_eval["accuracy"] - val["accuracy"]
            ),

            "system/epoch_seconds": elapsed,
        }

        history.append(metrics)

        if run is not None:
            run.log(metrics)

            # NEW: Absolute best observed values.
            run.summary["observed/min_val_loss"] = (
                observed_min_loss
            )
            run.summary["observed/max_val_accuracy"] = (
                observed_max_accuracy
            )

        # ---------------------------------------------------
        # 9. Print epoch results
        # ---------------------------------------------------

        if epoch == 1 or epoch % print_every == 0:

            print(
                f"Epoch {epoch:03d} | "
                f"train loss={train['loss']:.4f} "
                f"acc={train['accuracy']:.3f} | "
                f"val loss={val['loss']:.4f} "
                f"acc={val['accuracy']:.3f} | "
                f"best epoch={best_epoch} "
                f"(by val/{selection_metric})"
            )

        # ---------------------------------------------------
        # 10. Early stopping
        # ---------------------------------------------------

        if (
            patience is not None
            and epochs_without_improvement >= patience
        ):

            print(
                "Early stopping: no checkpoint-selection "
                f"improvement in {patience} epochs "
                f"(val/{selection_metric})."
            )

            break

    # -------------------------------------------------------
    # 11. Restore selected checkpoint
    # -------------------------------------------------------

    state = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True,
    )

    model.load_state_dict(
        state["model_state_dict"]
    )

    # -------------------------------------------------------
    # 12. Final W&B summary
    # -------------------------------------------------------

    if run is not None:

        run.summary["train/optimizer_steps"] = (
            optimizer_step
        )

        if device.type == "cuda":
            run.summary["system/peak_gpu_memory_gib"] = (
                torch.cuda.max_memory_allocated(device)
                / (1024**3)
            )

    # -------------------------------------------------------
    # 13. Return results
    # -------------------------------------------------------

    return {
        "best_epoch": best_epoch,
        "best_val_loss": best_loss,
        "best_val_accuracy": best_accuracy,
        "selection_metric": selection_metric,
        "observed_min_val_loss": observed_min_loss,
        "observed_max_val_accuracy": observed_max_accuracy,
        "optimizer_steps": optimizer_step,
        "checkpoint": str(checkpoint_path),
        "history": history,
    }
