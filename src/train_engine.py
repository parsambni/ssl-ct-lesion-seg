"""
Train engine: training and validation loops with AMP and GC.
"""
import os
import gc
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from typing import Dict, Optional, Callable
import csv
from tqdm import tqdm
import logging

logger = logging.getLogger(__name__)


class TrainEngine:
    """Training engine with optional mixed precision."""

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        device: str = "cpu",
        scheduler: Optional[object] = None
    ):
        self.model = model
        self.optimizer = optimizer
        self.device = device
        self.scheduler = scheduler

        self.train_losses = []
        self.val_metrics = []

        # AMP: only when running on CUDA
        self.use_amp = (device == "cuda" and torch.cuda.is_available())
        if self.use_amp:
            self.scaler = torch.amp.GradScaler("cuda")
            logger.info("AMP enabled (float16)")
        else:
            self.scaler = None
            logger.info("AMP disabled (CPU mode)")

    def train_epoch(
        self,
        train_loader: DataLoader,
        loss_fn: Callable,
        epoch: int
    ) -> Dict[str, float]:
        self.model.train()

        total_loss = 0.0
        num_batches = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch} Train", leave=False)

        for batch_idx, batch in enumerate(pbar):
            images = batch["image"].to(self.device)
            labels = batch["label"].to(self.device)

            self.optimizer.zero_grad()

            if self.use_amp:
                with torch.amp.autocast("cuda"):
                    logits = self.model(images)
                    loss = loss_fn(logits, labels)
                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                logits = self.model(images)
                loss = loss_fn(logits, labels)
                loss.backward()
                self.optimizer.step()

            total_loss += loss.item()
            num_batches += 1
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})

        avg_loss = total_loss / max(1, num_batches)
        self.train_losses.append(avg_loss)

        if self.scheduler is not None:
            if hasattr(self.scheduler, 'step'):
                self.scheduler.step()

        # GC: free memory after every epoch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()

        return {"train_loss": avg_loss}

    def evaluate(
        self,
        val_loader: DataLoader,
        loss_fn: Callable,
        metric_fn: Optional[Callable] = None,
        epoch: int = 0
    ) -> Dict[str, float]:
        self.model.eval()

        total_loss = 0.0
        num_batches = 0
        all_metrics = []

        with torch.no_grad():
            pbar = tqdm(val_loader, desc=f"Epoch {epoch} Val", leave=False)

            for batch in pbar:
                images = batch["image"].to(self.device)
                labels = batch["label"].to(self.device)

                if self.use_amp:
                    with torch.amp.autocast("cuda"):
                        logits = self.model(images)
                        loss = loss_fn(logits, labels)
                else:
                    logits = self.model(images)
                    loss = loss_fn(logits, labels)

                total_loss += loss.item()
                num_batches += 1

                if metric_fn is not None:
                    batch_metrics = metric_fn(logits, labels)
                    all_metrics.append(batch_metrics)

        avg_loss = total_loss / max(1, num_batches)
        metrics = {"val_loss": avg_loss}

        if all_metrics:
            for key in all_metrics[0].keys():
                values = [m[key] for m in all_metrics]
                metrics[f"val_{key}"] = sum(values) / len(values)

        self.val_metrics.append(metrics)

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()

        return metrics

    def save_checkpoint(self, save_dir: str, name: str = "checkpoint.pt"):
        os.makedirs(save_dir, exist_ok=True)
        filepath = os.path.join(save_dir, name)
        torch.save({
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict() if self.scheduler else None,
        }, filepath)
        logger.info(f"Checkpoint saved to {filepath}")

    def load_checkpoint(self, filepath: str):
        checkpoint = torch.load(filepath, map_location=self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if self.scheduler is not None and checkpoint["scheduler_state_dict"] is not None:
            self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        logger.info(f"Checkpoint loaded from {filepath}")


class SSLTrainEngine(TrainEngine):
    """Training engine for semi-supervised learning."""

    def train_epoch(
        self,
        labeled_loader: DataLoader,
        unlabeled_loader: DataLoader,
        loss_fn: Callable,
        epoch: int,
        augmentation_fn: Optional[Callable] = None
    ) -> Dict[str, float]:
        self.model.train()

        if hasattr(loss_fn, 'set_epoch'):
            loss_fn.set_epoch(epoch)

        total_sup_loss = 0.0
        total_cons_loss = 0.0
        total_loss = 0.0
        num_batches = 0

        unlabeled_iter = iter(unlabeled_loader)
        pbar = tqdm(labeled_loader, desc=f"Epoch {epoch} SSL Train", leave=False)

        for batch_idx, labeled_batch in enumerate(pbar):
            try:
                unlabeled_batch = next(unlabeled_iter)
            except StopIteration:
                unlabeled_iter = iter(unlabeled_loader)
                unlabeled_batch = next(unlabeled_iter)

            labeled_images = labeled_batch["image"].to(self.device)
            labeled_labels = labeled_batch["label"].to(self.device)
            unlabeled_images = unlabeled_batch["image"].to(self.device)

            all_images = torch.cat([labeled_images, unlabeled_images], dim=0)
            self.optimizer.zero_grad()
            all_logits = self.model(all_images)
            labeled_logits = all_logits[:labeled_images.shape[0]]
            loss = loss_fn(labeled_logits, labeled_labels)
            loss.backward()
            self.optimizer.step()

            total_loss += loss.item()
            num_batches += 1
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})

        avg_loss = total_loss / max(1, num_batches)
        self.train_losses.append(avg_loss)

        if self.scheduler is not None:
            if hasattr(self.scheduler, 'step'):
                self.scheduler.step()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()

        return {
            "train_loss": avg_loss,
            "sup_loss": total_sup_loss / max(1, num_batches),
            "cons_loss": total_cons_loss / max(1, num_batches)
        }


class MetricsLogger:
    """Log metrics to CSV file."""

    def __init__(self, log_path: str):
        self.log_path = log_path
        self.fieldnames = None

    def log_metrics(self, metrics: Dict, step: int):
        if self.fieldnames is None:
            self.fieldnames = ["step"] + sorted(metrics.keys())
            with open(self.log_path, 'w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=self.fieldnames)
                writer.writeheader()

        row = {"step": step}
        row.update(metrics)
        with open(self.log_path, 'a', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=self.fieldnames)
            writer.writerow(row)
