from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
sys.path.append(str(SRC_ROOT))

from tesla_bev.datasets.nuscenes_dataset import NuScenesMiniDataset
from tesla_bev.datasets.dataloader import build_dataloader


def main():
    dataset = NuScenesMiniDataset(
        manifest_path="data/processed/nuscenes_mini_manifest.json",
        dataroot="data/raw/nuscenes",
        image_size=(256, 256),
        return_images=True,
    )

    dataloader = build_dataloader(
        dataset=dataset,
        batch_size=4,
        shuffle=False,
        num_workers=0,
    )

    batch = next(iter(dataloader))

    print(f"Batch image tensor shape: {batch['images'].shape}")
    print(f"Batch size from scene names: {len(batch['scene_names'])}")
    print(f"First scene: {batch['scene_names'][0]}")
    print(f"First location: {batch['locations'][0]}")
    print(f"First timestamp: {batch['timestamps'][0]}")
    print(f"First num_annotations: {batch['num_annotations'][0]}")
    print(f"First annotation summary sample: {list(batch['annotation_summaries'][0].items())[:5]}")


if __name__ == "__main__":
    main()