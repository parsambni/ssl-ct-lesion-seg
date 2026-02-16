"""
Dataset module: Lazy-loading 2D slices from 3D volumes.
"""
import torch
from torch.utils.data import Dataset
from typing import List, Optional, Callable, Dict
import numpy as np
import nibabel as nib
import logging

from src.data import DatasetDiscovery, CTPreprocessor

logger = logging.getLogger(__name__)


class SliceDataset(Dataset):
    """Memory-efficient: only index stored, data loaded on demand."""

    def __init__(
        self,
        patient_ids: List[str],
        discovery: DatasetDiscovery,
        mode: str = "ct",
        slice_thickness: int = 1,
        transform: Optional[Callable] = None,
        min_slice_coverage: float = 0.0,
        track_label_status: bool = True
    ):
        self.patient_ids = patient_ids
        self.discovery = discovery
        self.mode = mode
        self.slice_thickness = slice_thickness
        self.transform = transform
        self.min_slice_coverage = min_slice_coverage
        self.track_label_status = track_label_status

        self.slices = []
        self._build_index()

    def _build_index(self):
        """Build index of slices without loading any pixel data."""
        loaded_count = 0
        error_count = 0

        for patient_id in self.patient_ids:
            try:
                is_labeled = True
                if self.track_label_status:
                    is_labeled = patient_id in self.discovery.labeled_patients

                # Only read header to get shape - no RAM used for pixel data
                for ext in ['.nii.gz', '.nii']:
                    path = self.discovery.images_dir / f"{patient_id}{ext}"
                    if path.exists():
                        img_nii = nib.load(str(path))
                        num_slices = img_nii.shape[2]
                        break
                else:
                    continue

                for z in range(0, num_slices, self.slice_thickness):
                    self.slices.append({
                        "patient_id": patient_id,
                        "z_index": z,
                        "is_labeled": is_labeled,
                    })

                loaded_count += 1
            except Exception as e:
                logger.warning(f"Error indexing {patient_id}: {e}")
                error_count += 1

        logger.info(
            f"Indexed {len(self.slices)} slices from {loaded_count} patients "
            f"({error_count} errors)"
        )

    def __len__(self) -> int:
        return len(self.slices)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        slice_info = self.slices[idx]
        patient_id = slice_info["patient_id"]
        z = slice_info["z_index"]

        # Load volume on demand
        img_vol = self.discovery.load_image(patient_id)
        label_vol = self.discovery.load_label(patient_id)

        # Normalize
        if self.mode == "ct":
            img_vol = CTPreprocessor.apply_ct_window(img_vol)
        elif self.mode == "zscore":
            img_vol = CTPreprocessor.normalize_zscore(img_vol)
        else:
            img_vol = CTPreprocessor.normalize_minmax(img_vol)

        # Extract single slice
        img_2d = img_vol[:, :, z].astype(np.float32)
        label_2d = label_vol[:, :, z].astype(np.int32)

        # Add channel dim: (H, W) -> (1, H, W)
        img_2d = img_2d[np.newaxis, :, :]

        # Augmentation
        if self.transform is not None:
            if isinstance(self.transform, (list, tuple)):
                aug = self.transform[int(np.random.randint(0, len(self.transform)))]
                img_2d = aug(img_2d)
            else:
                img_2d = self.transform(img_2d)

        img_tensor = torch.from_numpy(img_2d.astype(np.float32)).float()
        label_tensor = torch.from_numpy(label_2d).long()

        result = {
            "image": img_tensor,
            "label": label_tensor,
            "patient_id": patient_id,
            "z_index": z,
        }
        if self.track_label_status:
            result["is_labeled"] = slice_info["is_labeled"]

        return result

    def get_label_distribution(self) -> Dict[int, int]:
        """Sample slices randomly to estimate label distribution."""
        dist: Dict[int, int] = {}
        sample_size = min(50, len(self.slices))
        sample_indices = np.random.choice(len(self.slices), sample_size, replace=False)
        for i in sample_indices:
            item = self[i]
            for val in item["label"].unique().tolist():
                dist[val] = dist.get(val, 0) + 1
        return dist
