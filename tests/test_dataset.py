"""
test_dataset.py: Tests for SliceDataset to ensure lazy-loading behavior.
"""
import os
import tempfile
import pytest
import numpy as np
import nibabel as nib
from pathlib import Path

# Add src to path
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.data import DatasetDiscovery
from src.dataset import SliceDataset


@pytest.fixture
def synthetic_dataset():
    """Create a minimal synthetic dataset for testing."""
    with tempfile.TemporaryDirectory() as tmpdir:
        # Create directory structure (direct children)
        images_dir = Path(tmpdir) / "imagesTr"
        labels_dir = Path(tmpdir) / "labelsTr"
        images_dir.mkdir()
        labels_dir.mkdir()
        
        # Create a small synthetic 3D volume
        for patient_id in ["patient_001", "patient_002", "patient_003"]:
            # Synthetic 3D image (10x10x5)
            img_vol = np.random.randn(10, 10, 5).astype(np.float32) * 100  # Fake HU
            label_vol = np.zeros((10, 10, 5), dtype=np.int32)
            label_vol[3:7, 3:7, 1:4] = 1  # Tumor in center
            
            # Save as NIfTI
            img_nii = nib.Nifti1Image(img_vol, np.eye(4))
            label_nii = nib.Nifti1Image(label_vol, np.eye(4))
            
            # Save without .gz suffix - nibabel will handle it
            nib.save(img_nii, str(images_dir / f"{patient_id}.nii"))
            nib.save(label_nii, str(labels_dir / f"{patient_id}.nii"))
        
        yield tmpdir


def test_slice_dataset_initialization(synthetic_dataset):
    """Test that SliceDataset only indexes slices during init (no full loading)."""
    discovery = DatasetDiscovery(synthetic_dataset)
    patient_ids = discovery.get_patient_ids()
    
    # Create dataset
    dataset = SliceDataset(
        patient_ids=patient_ids,
        discovery=discovery,
        mode="ct",
        slice_thickness=1,
        min_slice_coverage=0.0
    )
    
    # Should have 15 slices (3 patients * 5 slices each)
    assert len(dataset) == 15
    
    # Check that slices only contain metadata, not pixel data
    for slice_info in dataset.slices:
        assert "patient_id" in slice_info
        assert "z_index" in slice_info
        assert "is_labeled" in slice_info
        # Ensure no pixel data is stored
        assert "image" not in slice_info
        assert "label" not in slice_info


def test_slice_dataset_getitem(synthetic_dataset):
    """Test that __getitem__ loads data on demand."""
    discovery = DatasetDiscovery(synthetic_dataset)
    patient_ids = discovery.get_patient_ids()
    
    dataset = SliceDataset(
        patient_ids=patient_ids,
        discovery=discovery,
        mode="ct",
        slice_thickness=1
    )
    
    # Get first item
    item = dataset[0]
    
    # Check return format
    assert "image" in item
    assert "label" in item
    assert "patient_id" in item
    assert "z_index" in item
    assert "is_labeled" in item
    
    # Check shapes
    assert item["image"].shape[0] == 1  # Channel dimension
    assert item["image"].shape[1] == 10  # Height
    assert item["image"].shape[2] == 10  # Width
    assert item["label"].shape == (10, 10)


def test_slice_dataset_slice_thickness(synthetic_dataset):
    """Test slice thickness parameter."""
    discovery = DatasetDiscovery(synthetic_dataset)
    patient_ids = discovery.get_patient_ids()
    
    # With slice_thickness=2, should get 3 slices per patient (z=0,2,4)
    dataset = SliceDataset(
        patient_ids=patient_ids,
        discovery=discovery,
        mode="ct",
        slice_thickness=2
    )
    
    # 3 patients * 3 slices = 9
    assert len(dataset) == 9


def test_slice_dataset_normalization_modes(synthetic_dataset):
    """Test different normalization modes."""
    discovery = DatasetDiscovery(synthetic_dataset)
    patient_ids = discovery.get_patient_ids()[:1]  # Just one patient
    
    # Test CT mode
    dataset_ct = SliceDataset(
        patient_ids=patient_ids,
        discovery=discovery,
        mode="ct"
    )
    item_ct = dataset_ct[0]
    assert item_ct["image"].min() >= 0.0
    assert item_ct["image"].max() <= 1.0
    
    # Test minmax mode
    dataset_minmax = SliceDataset(
        patient_ids=patient_ids,
        discovery=discovery,
        mode="minmax"
    )
    item_minmax = dataset_minmax[0]
    assert item_minmax["image"].min() >= 0.0
    assert item_minmax["image"].max() <= 1.0
    
    # Test zscore mode
    dataset_zscore = SliceDataset(
        patient_ids=patient_ids,
        discovery=discovery,
        mode="zscore"
    )
    item_zscore = dataset_zscore[0]
    # Z-score normalization should produce values within reasonable range
    # CTPreprocessor clips to [-3, 3] then rescales to [0, 1]
    assert item_zscore["image"].min() >= 0.0
    assert item_zscore["image"].max() <= 1.0


def test_slice_dataset_label_tracking(synthetic_dataset):
    """Test labeled/unlabeled tracking."""
    discovery = DatasetDiscovery(synthetic_dataset, label_budget=0.5, budget_seed=42)
    patient_ids = discovery.get_patient_ids()
    
    # Track label status
    dataset = SliceDataset(
        patient_ids=patient_ids,
        discovery=discovery,
        track_label_status=True
    )
    
    # Some should be labeled, some unlabeled
    labeled_count = sum(1 for s in dataset.slices if s["is_labeled"])
    unlabeled_count = len(dataset.slices) - labeled_count
    
    assert labeled_count > 0
    assert unlabeled_count > 0


def test_slice_dataset_get_label_distribution(synthetic_dataset):
    """Test get_label_distribution method."""
    discovery = DatasetDiscovery(synthetic_dataset)
    patient_ids = discovery.get_patient_ids()
    
    dataset = SliceDataset(
        patient_ids=patient_ids,
        discovery=discovery,
        mode="ct"
    )
    
    dist = dataset.get_label_distribution()
    
    # Should have at least background class
    assert 0 in dist
    # Should have tumor class
    assert 1 in dist
    # Should be positive counts
    assert all(count > 0 for count in dist.values())


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
