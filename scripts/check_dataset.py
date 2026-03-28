from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
sys.path.append(str(SRC_ROOT))

from tesla_bev.datasets.nuscenes_dataset import NuScenesMiniDataset


def main():
    dataset = NuScenesMiniDataset(
        manifest_path="data/processed/nuscenes_mini_manifest.json",
        dataroot="data/raw/nuscenes",
        image_size=(256, 256),
        return_images=True,
    )

    print(f"Dataset size: {len(dataset)}")

    sample = dataset[0]
    print(f"Scene name: {sample['scene_name']}")
    print(f"Location: {sample['location']}")
    print(f"Timestamp: {sample['timestamp']}")
    print(f"Num annotations: {sample['num_annotations']}")
    print(f"Image tensor shape: {sample['images'].shape}")
    print(f"Top categories: {list(sample['annotation_summary'].items())[:5]}")


if __name__ == "__main__":
    main()