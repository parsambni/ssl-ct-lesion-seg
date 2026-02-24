#!/usr/bin/env python3
"""
Train with robust checkpointing + auto-resume.
Does NOT modify the original codebase; uses TrainEngine + new checkpointing helpers.
"""
import sys
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
from torch.utils.data import DataLoader, random_split

from src.utils import (
    set_seed, set_deterministic, load_config, merge_configs,
    setup_logging, save_config, get_device, count_parameters
)
from src.data import DatasetDiscovery
from src.dataset import SliceDataset
from src.models import UNet2D
from src.losses import DiceLoss
from src.train_engine import TrainEngine, MetricsLogger
from src.transforms import WeakAugmentation
from src.checkpointing import save_full_checkpoint, load_full_checkpoint


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/supervised.yaml")
    p.add_argument("--data_root", default="/content/dataset/Task08_HepaticVessel")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--labeled_ratio", type=float, default=1.0)
    p.add_argument("--smoke", action="store_true")

    # New:
    p.add_argument("--resume", action="store_true", help="auto-resume from last.pt if exists")
    p.add_argument("--run_name", default=None, help="override experiment_name")
    args = p.parse_args()

    cfg = merge_configs(load_config("configs/base.yaml"), load_config(args.config))
    cfg["seed"] = args.seed
    cfg["data_root"] = args.data_root
    if args.run_name:
        cfg["experiment_name"] = args.run_name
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
    logger.info(f"Run dir: {run_dir}")

    # Data
    discovery = DatasetDiscovery(
        data_root=cfg["data_root"],
        label_budget=args.labeled_ratio,
        budget_seed=cfg["seed"]
    )
    labeled_patients = discovery.get_patient_ids(labeled_only=True)
    labeled_patients = labeled_patients[:2] if cfg.get("smoke_mode") else labeled_patients

    weak_aug = WeakAugmentation()
    slices = SliceDataset(
        patient_ids=labeled_patients,
        discovery=discovery,
        mode="ct",
        slice_thickness=cfg.get("slice_thickness", 1),
        transform=weak_aug,
        track_label_status=(args.labeled_ratio < 1.0)
    )
    if cfg.get("smoke_mode"):
        slices.slices = slices.slices[:cfg.get("smoke_samples", 2)]
 
    train_size = int(cfg.get("train_ratio", 0.8) * len(slices))
    val_size = len(slices) - train_size
    if val_size == 0:
        val_size = 1
        train_size = len(slices) - 1

    train_data, val_data = random_split(
        slices, [train_size, val_size],
        generator=torch.Generator().manual_seed(cfg["seed"])
    )
    # ===== DEBUG: Check lesion distribution =====
    train_lesion = 0
    for i in range(len(train_data)):
        if (train_data[i]["label"].numpy() > 0).any():
            train_lesion += 1

    val_lesion = 0
    for i in range(len(val_data)):
        if (val_data[i]["label"].numpy() > 0).any():
            val_lesion += 1

    print("Total train slices:", len(train_data))
    print("Train lesion slices:", train_lesion)

    print("Total val slices:", len(val_data))
    print("Val lesion slices:", val_lesion)
    # ============================================


    bs = cfg.get("batch_size", 8)
    from torch.utils.data import WeightedRandomSampler

    weights = []
    for idx in range(len(train_data)):
        sample = train_data[idx]
        has_lesion = (sample["label"].numpy() > 0).any()
        weights.append(20.0 if has_lesion else 1.0)   # ← این عدد مهمه

    sampler = WeightedRandomSampler(weights,
                                num_samples=len(weights),
                                replacement=True)

    train_loader = DataLoader(train_data,
                          batch_size=bs,
                          sampler=sampler,
                          num_workers=4,
                          pin_memory=True)
    val_loader = DataLoader(val_data,batch_size=bs,shuffle=False,num_workers=4,pin_memory=True)

    # Model/optim
    num_classes = discovery.num_classes
    model = UNet2D(
        in_channels=cfg.get("in_channels", 1),
        out_channels=num_classes,
        base_channels=cfg.get("base_channels", 32),
        dropout=cfg.get("dropout", 0.1)
    ).to(device)
    logger.info(f"Model params: {count_parameters(model):,}")

    lr = cfg.get("learning_rate", 1e-4)
    num_epochs = cfg.get("num_epochs", 50)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=cfg.get("weight_decay", 1e-5))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)

    engine = TrainEngine(model, optimizer, device, scheduler)
    loss_fn = DiceLoss()

    # Logging
    metrics_csv = str(run_dir / "metrics.csv")
    metrics_logger = MetricsLogger(log_path=metrics_csv)

    # Checkpoints
    ckpt_dir = run_dir / "checkpoints"
    last_ckpt = ckpt_dir / "last.pt"
    best_ckpt = ckpt_dir / "best.pt"

    start_epoch = 0
    best_val_loss = float("inf")

    if args.resume and last_ckpt.exists():
        try:
            last_epoch, best_val_loss, _, _ = load_full_checkpoint(engine=engine, path=str(last_ckpt))
            start_epoch = last_epoch + 1
            logger.info(f"Resumed from {last_ckpt} at epoch={start_epoch}, best_val_loss={best_val_loss:.6f}")
        except Exception as e:
            logger.warning(f"Resume failed ({e}). Starting from scratch.")

    logger.info("=" * 60)
    for epoch in range(start_epoch, num_epochs):
        train_m = engine.train_epoch(train_loader, loss_fn, epoch)
        val_m = engine.evaluate(val_loader, loss_fn, epoch=epoch)

        metrics_logger.log_metrics({**train_m, **val_m}, step=epoch)

        # Save last every epoch (critical)
        save_full_checkpoint(
            engine=engine,
            path=str(last_ckpt),
            epoch=epoch,
            best_val_loss=best_val_loss,
            cfg=cfg,
            extra={"train_loss": train_m.get("train_loss"), "val_loss": val_m.get("val_loss")}
        )

        # Save best
        if val_m["val_loss"] < best_val_loss:
            best_val_loss = val_m["val_loss"]
            save_full_checkpoint(
                engine=engine,
                path=str(best_ckpt),
                epoch=epoch,
                best_val_loss=best_val_loss,
                cfg=cfg,
                extra={"train_loss": train_m.get("train_loss"), "val_loss": val_m.get("val_loss")}
            )

        # Optional periodic snapshot
        if (epoch + 1) % cfg.get("save_interval", 5) == 0:
            snap = ckpt_dir / f"ckpt_epoch{epoch+1:03d}.pt"
            save_full_checkpoint(
                engine=engine,
                path=str(snap),
                epoch=epoch,
                best_val_loss=best_val_loss,
                cfg=cfg
            )

        if (epoch + 1) % 1 == 0:
            logger.info(
                f"Epoch {epoch:03d} | train_loss={train_m['train_loss']:.4f} | val_loss={val_m['val_loss']:.4f} "
                f"| best={best_val_loss:.4f}"
            )

    save_config(cfg, str(run_dir), "config_final.yaml")
    logger.info(f"Done. Run dir: {run_dir}")
    logger.info(f"Best ckpt: {best_ckpt}")
    logger.info(f"Last ckpt: {last_ckpt}")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()

