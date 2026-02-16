#!/usr/bin/env python3
"""Train supervised or semi-supervised segmentation models."""
import sys
import os
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import numpy as np
from torch.utils.data import DataLoader, random_split

from src.utils import (set_seed, set_deterministic, load_config, merge_configs,
                       setup_logging, save_config, get_device, count_parameters)
from src.data import DatasetDiscovery
from src.dataset import SliceDataset
from src.models import UNet2D
from src.losses import DiceLoss, ConsistencyLoss, ConfidenceGatedPseudoLoss
from src.metrics import SegmentationMetrics
from src.transforms import WeakAugmentation, StrongAugmentation, AdaptiveAugmentation
from src.ssl import MeanTeacher, MeanTeacherLoss, ReliabilityGating, PseudoLabelGenerator
from src.train_engine import TrainEngine, SSLTrainEngine, MetricsLogger


def compute_val_metrics(logits: torch.Tensor, labels: torch.Tensor) -> dict:
    """
    Compute validation metrics (Dice, Jaccard, Sensitivity, Specificity).
    
    Args:
        logits: Model predictions (B, C, H, W)
        labels: Ground truth labels (B, H, W)
        
    Returns:
        Dictionary of metrics
    """
    preds = logits.argmax(dim=1).cpu().numpy()
    labels_np = labels.cpu().numpy()
    num_classes = logits.shape[1]
    
    # Compute per-class metrics
    all_metrics = {}
    for class_id in range(1, num_classes):  # Skip background
        dice_scores = []
        jaccard_scores = []
        sensitivity_scores = []
        specificity_scores = []
        
        for i in range(preds.shape[0]):
            dice = SegmentationMetrics.dice_score(preds[i], labels_np[i], class_id=class_id)
            jaccard = SegmentationMetrics.jaccard_score(preds[i], labels_np[i], class_id=class_id)
            sens = SegmentationMetrics.sensitivity(preds[i], labels_np[i], class_id=class_id)
            spec = SegmentationMetrics.specificity(preds[i], labels_np[i], class_id=class_id)
            
            dice_scores.append(dice)
            jaccard_scores.append(jaccard)
            sensitivity_scores.append(sens)
            specificity_scores.append(spec)
        
        all_metrics[f"dice_class_{class_id}"] = np.mean(dice_scores)
        all_metrics[f"jaccard_class_{class_id}"] = np.mean(jaccard_scores)
        all_metrics[f"sensitivity_class_{class_id}"] = np.mean(sensitivity_scores)
        all_metrics[f"specificity_class_{class_id}"] = np.mean(specificity_scores)
    
    # Overall Dice (average across classes)
    dice_values = [all_metrics[k] for k in all_metrics.keys() if k.startswith("dice_class_")]
    all_metrics["dice"] = np.mean(dice_values) if dice_values else 0.0
    
    return all_metrics


def main():
    parser = argparse.ArgumentParser(description="Train segmentation model")
    parser.add_argument("--config", default="configs/supervised.yaml")
    parser.add_argument("--data_root", default="/content/dataset/Task07_Pancreas")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--labeled_ratio", type=float, default=1.0)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    # Load and merge configs
    cfg = merge_configs(load_config("configs/base.yaml"), load_config(args.config))
    cfg["seed"] = args.seed
    cfg["data_root"] = args.data_root
    if args.smoke:
        cfg.update({"smoke_mode": True, "smoke_samples": 2, "num_epochs": 2})

    set_seed(cfg["seed"])
    if cfg.get("deterministic"):
        set_deterministic(True)

    device = get_device()
    run_dir = Path(cfg["output_dir"]) / cfg["experiment_name"]
    run_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logging(str(run_dir))
    save_config(cfg, str(run_dir), "config.yaml")
    logger.info(f"Device: {device}, Seed: {cfg['seed']}")

    # Dataset discovery — pass label_budget and budget_seed (NOT seed=)
    discovery = DatasetDiscovery(
        data_root=cfg["data_root"],
        label_budget=args.labeled_ratio,
        budget_seed=cfg["seed"]
    )
    labeled_patients = discovery.get_patient_ids(labeled_only=True)
    all_patients = discovery.get_patient_ids()
    labeled_patients = labeled_patients[:2] if cfg.get("smoke_mode") else labeled_patients
    logger.info(f"Found {len(labeled_patients)} labeled patients, {discovery.num_classes} classes")

    # Create unlabeled patients list
    unlabeled_patients = [p for p in all_patients if p not in labeled_patients]
    logger.info(f"Unlabeled patients: {len(unlabeled_patients)}")

    # SliceDataset for labeled data — use patient_ids + discovery (NOT image_dir/label_dir)
    weak_aug = WeakAugmentation()
    labeled_slices = SliceDataset(
        patient_ids=labeled_patients,
        discovery=discovery,
        mode="ct",
        slice_thickness=cfg.get("slice_thickness", 1),
        transform=weak_aug,
        track_label_status=False  # Labeled data doesn't need status tracking
    )
    # Smoke mode: limit slices (attribute is .slices, NOT .data_list)
    if cfg.get("smoke_mode"):
        labeled_slices.slices = labeled_slices.slices[:cfg.get("smoke_samples", 2)]
    logger.info(f"Loaded {len(labeled_slices)} labeled slices")

    # Train/val split (only on labeled data)
    train_size = int(cfg.get("train_ratio", 0.8) * len(labeled_slices))
    val_size = len(labeled_slices) - train_size
    if val_size == 0:
        val_size = 1
        train_size = len(labeled_slices) - 1
    train_data, val_data = random_split(
        labeled_slices, [train_size, val_size],
        generator=torch.Generator().manual_seed(cfg["seed"])
    )
    bs = cfg.get("batch_size", 8)
    labeled_loader = DataLoader(train_data, batch_size=bs, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_data, batch_size=bs, shuffle=False, num_workers=0)
    logger.info(f"Train: {len(labeled_loader)}, Val: {len(val_loader)} batches")

    # Model — use out_channels + base_channels (NOT num_classes/init_filters)
    num_classes = discovery.num_classes
    model = UNet2D(
        in_channels=cfg.get("in_channels", 1),
        out_channels=num_classes,
        base_channels=cfg.get("base_channels", 32),
        dropout=cfg.get("dropout", 0.1)
    ).to(device)
    logger.info(f"Model: {count_parameters(model):,} parameters")

    # Optimizer & scheduler — create actual objects (NOT strings)
    lr = cfg.get("learning_rate", 1e-4)
    num_epochs = cfg.get("num_epochs", 50)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=cfg.get("weight_decay", 1e-5))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)

    # Loss
    dice_loss = DiceLoss()

    logger.info("=" * 60)
    ssl_mode = cfg.get("ssl_mode") or cfg.get("train_mode")

    if ssl_mode in ("meanteacher", "ssl"):
        # --- SEMI-SUPERVISED (Mean Teacher) ---
        logger.info(f"Semi-supervised: {len(labeled_patients)}/{len(all_patients)} labeled")

        # Create unlabeled dataset (no transform initially - adaptive aug applied in loop)
        unlabeled_slices = SliceDataset(
            patient_ids=unlabeled_patients,
            discovery=discovery,
            mode="ct",
            slice_thickness=cfg.get("slice_thickness", 1),
            transform=None,  # Will apply adaptive augmentation in training loop
            track_label_status=False
        )
        if cfg.get("smoke_mode"):
            unlabeled_slices.slices = unlabeled_slices.slices[:cfg.get("smoke_samples", 2)]
        logger.info(f"Loaded {len(unlabeled_slices)} unlabeled slices")

        unlabeled_loader = DataLoader(unlabeled_slices, batch_size=bs, shuffle=True, num_workers=0)

        # Create Mean Teacher model
        mean_teacher = MeanTeacher(model, ema_decay=cfg.get("ema_decay", 0.99))
        mean_teacher = mean_teacher.to(device)
        
        # Re-create optimizer for student parameters
        optimizer = torch.optim.Adam(
            mean_teacher.student.parameters(), 
            lr=lr, 
            weight_decay=cfg.get("weight_decay", 1e-5)
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)

        # Loss functions
        dice_loss = DiceLoss()
        consistency_loss = ConsistencyLoss("mse")
        ssl_loss_fn = MeanTeacherLoss(
            supervised_loss=dice_loss,
            consistency_loss=consistency_loss,
            lambda_consistency=cfg.get("lambda_consistency", 0.1),
            rampup_epochs=cfg.get("rampup_epochs", 10)
        )
        pseudo_loss_fn = ConfidenceGatedPseudoLoss(
            confidence_threshold=cfg.get("confidence_threshold", 0.9),
            base_loss="dice"
        )
        lambda_pseudo = cfg.get("lambda_pseudo", 0.1)

        # Reliability-aware targeted augmentation
        use_targeted_aug = cfg.get("use_targeted_augmentation", False)
        if use_targeted_aug:
            reliability_gating = ReliabilityGating(
                confidence_threshold=cfg.get("confidence_threshold", 0.9),
                min_augmentation_strength=cfg.get("min_augmentation_strength", 0.3),
                max_augmentation_strength=cfg.get("max_augmentation_strength", 1.0)
            )
            adaptive_aug = AdaptiveAugmentation(
                min_strength=cfg.get("min_augmentation_strength", 0.3),
                max_strength=cfg.get("max_augmentation_strength", 1.0)
            )
            logger.info("Reliability-aware targeted augmentation enabled")

        # Training engine
        engine = SSLTrainEngine(mean_teacher.student, optimizer, device, scheduler)

        # MetricsLogger
        metrics_csv = str(run_dir / "metrics.csv")
        metrics_logger = MetricsLogger(log_path=metrics_csv)

        # Training loop
        best_val_dice = 0.0
        best_val_loss = float('inf')
        
        for epoch in range(num_epochs):
            mean_teacher.student.train()
            ssl_loss_fn.set_epoch(epoch)

            total_loss = 0.0
            total_sup_loss = 0.0
            total_cons_loss = 0.0
            total_pseudo_loss = 0.0
            num_batches = 0

            unlabeled_iter = iter(unlabeled_loader)

            for batch_idx, labeled_batch in enumerate(labeled_loader):
                # Get unlabeled batch
                try:
                    unlabeled_batch = next(unlabeled_iter)
                except StopIteration:
                    unlabeled_iter = iter(unlabeled_loader)
                    unlabeled_batch = next(unlabeled_iter)

                labeled_images = labeled_batch["image"].to(device)
                labeled_labels = labeled_batch["label"].to(device)
                unlabeled_images = unlabeled_batch["image"].to(device)

                # Apply targeted augmentation if enabled
                if use_targeted_aug:
                    # Get teacher confidence for each unlabeled sample
                    with torch.no_grad():
                        teacher_logits_for_conf = mean_teacher.forward_teacher(unlabeled_images)
                        teacher_confidence = mean_teacher.get_teacher_confidence(
                            unlabeled_images, 
                            method=cfg.get("reliability_method", "entropy")
                        )
                    
                    # Apply adaptive augmentation to each sample based on its mean confidence
                    augmented_unlabeled = []
                    for i in range(unlabeled_images.shape[0]):
                        img = unlabeled_images[i].cpu().numpy()  # (C, H, W) - removed batch dim
                        mean_confidence = teacher_confidence[i].mean().item()
                        aug_img = adaptive_aug(img, confidence=mean_confidence)
                        augmented_unlabeled.append(torch.from_numpy(aug_img))
                    unlabeled_images_aug = torch.stack(augmented_unlabeled, dim=0).to(device)
                else:
                    unlabeled_images_aug = unlabeled_images

                # Forward pass
                optimizer.zero_grad()

                # Student predictions
                student_logits_labeled = mean_teacher.forward_student(labeled_images)
                student_logits_unlabeled = mean_teacher.forward_student(unlabeled_images_aug)

                # Teacher predictions (on original unlabeled images, not augmented)
                teacher_logits_unlabeled = mean_teacher.forward_teacher(unlabeled_images)

                # Generate pseudo-labels
                pseudo_labels, teacher_confidence = PseudoLabelGenerator.generate_pseudo_labels(
                    teacher_logits_unlabeled,
                    confidence_threshold=0.0,
                    return_confidence=True
                )

                # Supervised loss
                sup_loss = dice_loss(student_logits_labeled, labeled_labels)

                # Consistency loss
                cons_loss = consistency_loss(student_logits_unlabeled, teacher_logits_unlabeled)
                cons_weight = ssl_loss_fn.get_consistency_weight()

                # Pseudo-label loss
                pseudo_loss = pseudo_loss_fn(student_logits_unlabeled, pseudo_labels, teacher_confidence)

                # Total loss
                total = sup_loss + cons_weight * cons_loss + lambda_pseudo * pseudo_loss

                # Backward
                total.backward()
                optimizer.step()

                # Update teacher
                mean_teacher.update_teacher()

                # Track losses
                total_loss += total.item()
                total_sup_loss += sup_loss.item()
                total_cons_loss += cons_loss.item()
                total_pseudo_loss += pseudo_loss.item()
                num_batches += 1

            # Average losses
            avg_loss = total_loss / max(1, num_batches)
            avg_sup_loss = total_sup_loss / max(1, num_batches)
            avg_cons_loss = total_cons_loss / max(1, num_batches)
            avg_pseudo_loss = total_pseudo_loss / max(1, num_batches)

            # Step scheduler
            if scheduler is not None:
                scheduler.step()

            # Validation
            val_metrics = engine.evaluate(val_loader, dice_loss, metric_fn=compute_val_metrics, epoch=epoch)
            val_dice = val_metrics.get("val_dice", 0.0)

            # Log metrics
            train_metrics = {
                "train_loss": avg_loss,
                "sup_loss": avg_sup_loss,
                "cons_loss": avg_cons_loss,
                "pseudo_loss": avg_pseudo_loss,
                "cons_weight": cons_weight
            }
            metrics_logger.log_metrics({**train_metrics, **val_metrics}, step=epoch)

            # Periodic logging
            if (epoch + 1) % 5 == 0 or epoch == num_epochs - 1:
                logger.info(
                    f"Epoch {epoch:03d} | train_loss: {avg_loss:.4f} | "
                    f"sup: {avg_sup_loss:.4f} | cons: {avg_cons_loss:.4f} | "
                    f"pseudo: {avg_pseudo_loss:.4f} | val_loss: {val_metrics['val_loss']:.4f} | "
                    f"val_dice: {val_dice:.4f}"
                )

            # Save best checkpoint based on val_dice
            if val_dice > best_val_dice:
                best_val_dice = val_dice
                engine.save_checkpoint(str(run_dir), "best_dice.pt")
                logger.info(f"New best val_dice: {best_val_dice:.4f}")

            # Save best checkpoint based on val_loss
            if val_metrics["val_loss"] < best_val_loss:
                best_val_loss = val_metrics["val_loss"]
                engine.save_checkpoint(str(run_dir), "best_loss.pt")

            # Periodic checkpoint
            if (epoch + 1) % cfg.get("save_interval", 5) == 0:
                engine.save_checkpoint(str(run_dir), f"ckpt_epoch{epoch+1:03d}.pt")

        engine.save_checkpoint(str(run_dir), "final.pt")
        logger.info(f"Best val_dice: {best_val_dice:.4f}, Best val_loss: {best_val_loss:.4f}")

    else:
        # --- SUPERVISED ---
        logger.info(f"Supervised: all {len(labeled_slices)} samples labeled")

        engine = TrainEngine(model, optimizer, device, scheduler)

        # MetricsLogger
        metrics_csv = str(run_dir / "metrics.csv")
        metrics_logger = MetricsLogger(log_path=metrics_csv)

        best_val_loss = float('inf')
        best_val_dice = 0.0
        
        for epoch in range(num_epochs):
            train_m = engine.train_epoch(labeled_loader, dice_loss, epoch)
            val_m = engine.evaluate(val_loader, dice_loss, metric_fn=compute_val_metrics, epoch=epoch)
            metrics_logger.log_metrics({**train_m, **val_m}, step=epoch)

            val_dice = val_m.get("val_dice", 0.0)

            if (epoch + 1) % 5 == 0 or epoch == num_epochs - 1:
                logger.info(
                    f"Epoch {epoch:03d} | train_loss: {train_m['train_loss']:.4f} | "
                    f"val_loss: {val_m['val_loss']:.4f} | val_dice: {val_dice:.4f}"
                )

            if val_dice > best_val_dice:
                best_val_dice = val_dice
                engine.save_checkpoint(str(run_dir), "best_dice.pt")

            if val_m['val_loss'] < best_val_loss:
                best_val_loss = val_m['val_loss']
                engine.save_checkpoint(str(run_dir), "best_loss.pt")

            if (epoch + 1) % cfg.get("save_interval", 5) == 0:
                engine.save_checkpoint(str(run_dir), f"ckpt_epoch{epoch+1:03d}.pt")

        engine.save_checkpoint(str(run_dir), "final.pt")
        logger.info(f"Best val_dice: {best_val_dice:.4f}, Best val_loss: {best_val_loss:.4f}")

    logger.info("=" * 60)
    save_config(cfg, str(run_dir), "config_final.yaml")
    logger.info(f"Done. Results in {run_dir}")


if __name__ == "__main__":
    main()
