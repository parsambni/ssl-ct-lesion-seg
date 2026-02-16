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

                # Try to find the image file with .nii.gz or .nii extension
                img_path = None
                for ext in ['.nii.gz', '.nii']:
                    path = self.discovery.images_dir / f"{patient_id}{ext}"
                    if path.exists():
                        img_path = path
                        break
                
                # Skip this patient if no valid image file found
                if img_path is None:
                    continue

                img_nii = nib.load(str(img_path))
                num_slices = img_nii.shape[2]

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

        img_vol = self.discovery.load_image(patient_id)
        label_vol = self.discovery.load_label(patient_id)

        if self.mode == "ct":
            img_vol = CTPreprocessor.apply_ct_window(img_vol)
        elif self.mode == "zscore":
            img_vol = CTPreprocessor.normalize_zscore(img_vol)
        else:
            img_vol = CTPreprocessor.normalize_minmax(img_vol)

        img_2d = img_vol[:, :, z].astype(np.float32)
        label_2d = label_vol[:, :, z].astype(np.int32)

        img_2d = img_2d[np.newaxis, :, :]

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
        """Sample a few slices to estimate label distribution.
        
        Note: Due to lazy loading, this method loads a small number of full
        volumes. Call sparingly to avoid unnecessary I/O.
        """
        dist: Dict[int, int] = {}
        sample_size = min(10, len(self.slices))
        for i in range(sample_size):
            item = self[i]
            for val in item["label"].unique().tolist():
                dist[val] = dist.get(val, 0) + 1
        return dist
