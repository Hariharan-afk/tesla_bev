from pathlib import Path
import json

import cv2
import torch
from torch.utils.data import Dataset


CAMERAS = [
    "CAM_FRONT_LEFT",
    "CAM_FRONT",
    "CAM_FRONT_RIGHT",
    "CAM_BACK_LEFT",
    "CAM_BACK",
    "CAM_BACK_RIGHT",
]


class NuScenesMiniDataset(Dataset):
    def __init__(
        self,
        manifest_path: str = "data/processed/nuscenes_mini_manifest.json",
        dataroot: str = "data/raw/nuscenes",
        cameras: list[str] | None = None,
        image_size: tuple[int, int] | None = (256, 256),
        return_images: bool = True,
    ):
        self.manifest_path = Path(manifest_path)
        self.dataroot = Path(dataroot)
        self.cameras = cameras or CAMERAS
        self.image_size = image_size
        self.return_images = return_images

        with open(self.manifest_path, "r", encoding="utf-8") as f:
            self.records = json.load(f)

        self.records = [r for r in self.records if r["all_cameras_present"]]

    def __len__(self):
        return len(self.records)

    def _load_image(self, relative_path: str):
        image_path = self.dataroot / relative_path
        image = cv2.imread(str(image_path))
        if image is None:
            raise FileNotFoundError(f"Could not load image: {image_path}")

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        if self.image_size is not None:
            image = cv2.resize(image, self.image_size, interpolation=cv2.INTER_LINEAR)

        image = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
        return image

    def __getitem__(self, idx):
        record = self.records[idx]

        sample = {
            "scene_name": record["scene_name"],
            "location": record["location"],
            "sample_token": record["sample_token"],
            "timestamp": record["timestamp"],
            "num_annotations": record["num_annotations"],
            "annotation_summary": record["annotation_summary"],
            "camera_paths": record["camera_paths"],
        }

        if self.return_images:
            images = []
            for cam in self.cameras:
                img_tensor = self._load_image(record["camera_paths"][cam])
                images.append(img_tensor)

            sample["images"] = torch.stack(images, dim=0)  # [6, 3, H, W]

        return sample