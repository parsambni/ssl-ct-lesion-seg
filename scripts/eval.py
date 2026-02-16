#!/usr/bin/env python3
"""
eval.py: Evaluation on test set with per-lesion size stratification.
"""
import os
import sys
import argparse
import json
import logging
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import numpy as np
from torch.utils.data import DataLoader

from src.utils import setup_logging, get_device
from src.data import DatasetDiscovery
from src.dataset import SliceDataset
from src.models import UNet2D
from src.metrics import SegmentationMetrics


def classify_lesion_size(label_2d: np.ndarray, class_id: int) -> str:
    """
    Classify lesion size category based on percentage of image.
    
    Args:
        label_2d: 2D label mask (H, W)
        class_id: Class to evaluate
        
    Returns:
        Category: "no_lesion", "small" (<1%), "medium" (1-5%), or "large" (>5%)
    """
    class_mask = (label_2d == class_id).astype(np.float32)
    lesion_pixels = np.sum(class_mask)
    total_pixels = label_2d.size
    
    if lesion_pixels == 0:
        return "no_lesion"
    
    lesion_percentage = (lesion_pixels / total_pixels) * 100
    
    if lesion_percentage < 1.0:
        return "small"
    elif lesion_percentage < 5.0:
        return "medium"
    else:
        return "large"


def evaluate_model(checkpoint_path: str, data_root: str, test_ids: list, device: str, num_classes: int = 3):
    """
    Evaluate model on test set.
    
    Args:
        checkpoint_path: Path to model checkpoint
        data_root: Data root directory
        test_ids: List of test patient IDs
        device: Device to use
        num_classes: Number of classes (default 3 for Task07)
        
    Returns:
        Dictionary of metrics per class with stratification
    """
    logger = logging.getLogger(__name__)
    
    # Load model
    # NOTE: base_channels must match the value used during training
    model = UNet2D(in_channels=1, out_channels=num_classes, base_channels=16)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()
    
    # Load dataset
    discovery = DatasetDiscovery(data_root)
    test_dataset = SliceDataset(
        test_ids, discovery,
        mode="ct",
        slice_thickness=1,
        transform=None
    )
    
    test_loader = DataLoader(test_dataset, batch_size=8, shuffle=False, num_workers=0)
    
    # Initialize metrics storage per class
    results = {}
    for class_id in range(1, num_classes):  # Skip background (class 0)
        results[f"class_{class_id}"] = {
            "all": {"dice": [], "jaccard": [], "sensitivity": [], "specificity": []},
            "stratified_by_size": {
                "small": {"dice": [], "jaccard": [], "sensitivity": [], "specificity": []},
                "medium": {"dice": [], "jaccard": [], "sensitivity": [], "specificity": []},
                "large": {"dice": [], "jaccard": [], "sensitivity": [], "specificity": []},
                "no_lesion": {"dice": [], "jaccard": [], "sensitivity": [], "specificity": []}
            }
        }
    
    # Evaluate
    with torch.no_grad():
        for batch in test_loader:
            images = batch["image"].to(device)
            labels = batch["label"].to(device)
            
            logits = model(images)
            preds = logits.argmax(dim=1).cpu().numpy()
            labels_np = labels.cpu().numpy()
            
            for i in range(preds.shape[0]):
                pred_slice = preds[i]
                label_slice = labels_np[i]
                
                # Compute metrics for each foreground class
                for class_id in range(1, num_classes):
                    # Classify lesion size
                    size_category = classify_lesion_size(label_slice, class_id)
                    
                    # Compute metrics
                    dice = SegmentationMetrics.dice_score(pred_slice, label_slice, class_id=class_id)
                    jaccard = SegmentationMetrics.jaccard_score(pred_slice, label_slice, class_id=class_id)
                    sens = SegmentationMetrics.sensitivity(pred_slice, label_slice, class_id=class_id)
                    spec = SegmentationMetrics.specificity(pred_slice, label_slice, class_id=class_id)
                    
                    # Store overall metrics
                    results[f"class_{class_id}"]["all"]["dice"].append(dice)
                    results[f"class_{class_id}"]["all"]["jaccard"].append(jaccard)
                    results[f"class_{class_id}"]["all"]["sensitivity"].append(sens)
                    results[f"class_{class_id}"]["all"]["specificity"].append(spec)
                    
                    # Store stratified metrics
                    results[f"class_{class_id}"]["stratified_by_size"][size_category]["dice"].append(dice)
                    results[f"class_{class_id}"]["stratified_by_size"][size_category]["jaccard"].append(jaccard)
                    results[f"class_{class_id}"]["stratified_by_size"][size_category]["sensitivity"].append(sens)
                    results[f"class_{class_id}"]["stratified_by_size"][size_category]["specificity"].append(spec)
    
    # Aggregate metrics
    aggregated_results = {}
    for class_id in range(1, num_classes):
        class_key = f"class_{class_id}"
        aggregated_results[class_key] = {
            "dice_mean": np.mean(results[class_key]["all"]["dice"]),
            "dice_std": np.std(results[class_key]["all"]["dice"]),
            "jaccard_mean": np.mean(results[class_key]["all"]["jaccard"]),
            "jaccard_std": np.std(results[class_key]["all"]["jaccard"]),
            "sensitivity_mean": np.mean(results[class_key]["all"]["sensitivity"]),
            "specificity_mean": np.mean(results[class_key]["all"]["specificity"]),
            "stratified_by_size": {}
        }
        
        # Aggregate stratified metrics
        for size_cat in ["small", "medium", "large", "no_lesion"]:
            if len(results[class_key]["stratified_by_size"][size_cat]["dice"]) > 0:
                aggregated_results[class_key]["stratified_by_size"][size_cat] = {
                    "dice_mean": np.mean(results[class_key]["stratified_by_size"][size_cat]["dice"]),
                    "dice_std": np.std(results[class_key]["stratified_by_size"][size_cat]["dice"]),
                    "jaccard_mean": np.mean(results[class_key]["stratified_by_size"][size_cat]["jaccard"]),
                    "sensitivity_mean": np.mean(results[class_key]["stratified_by_size"][size_cat]["sensitivity"]),
                    "specificity_mean": np.mean(results[class_key]["stratified_by_size"][size_cat]["specificity"]),
                    "count": len(results[class_key]["stratified_by_size"][size_cat]["dice"])
                }
        
        logger.info(f"Class {class_id} Test Dice: {aggregated_results[class_key]['dice_mean']:.4f} ± {aggregated_results[class_key]['dice_std']:.4f}")
    
    return aggregated_results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to best.pt checkpoint")
    parser.add_argument("--data_root", type=str, default="dataset/Task07_Pancreas")
    parser.add_argument("--num_classes", type=int, default=3, help="Number of classes (including background)")
    parser.add_argument("--splits_file", type=str, default="splits/splits.json")
    parser.add_argument("--output_dir", type=str, default=".", help="Output directory")
    
    args = parser.parse_args()
    
    os.makedirs(args.output_dir, exist_ok=True)
    logger = setup_logging(args.output_dir)
    
    device = get_device()
    
    # Load splits
    with open(args.splits_file) as f:
        splits = json.load(f)
    
    # Evaluate
    metrics = evaluate_model(args.checkpoint, args.data_root, splits["test"], device, num_classes=args.num_classes)
    
    # Save
    output_file = Path(args.output_dir) / "eval_metrics.json"
    with open(output_file, 'w') as f:
        json.dump(metrics, f, indent=2)
    
    logger.info(f"Metrics saved to {output_file}")


if __name__ == "__main__":
    main()
