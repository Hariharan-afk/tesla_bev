from pathlib import Path
import sys

import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
sys.path.append(str(SRC_ROOT))

from tesla_bev.datasets.nuscenes_dataset import NuScenesMiniDataset
from tesla_bev.datasets.dataloader import build_dataloader

CAMERAS = [
    "CAM_FRONT_LEFT",
    "CAM_FRONT",
    "CAM_FRONT_RIGHT",
    "CAM_BACK_LEFT",
    "CAM_BACK",
    "CAM_BACK_RIGHT",
]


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
    first_sample_images = batch["images"][0]  # [6, 3, H, W]

    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    axes = axes.flatten()

    for ax, cam, image_tensor in zip(axes, CAMERAS, first_sample_images):
        image = image_tensor.permute(1, 2, 0).cpu().numpy()
        ax.imshow(image)
        ax.set_title(cam)
        ax.axis("off")

    fig.suptitle(
        f"{batch['scene_names'][0]} | {batch['locations'][0]} | {batch['timestamps'][0]}",
        fontsize=14
    )
    plt.tight_layout()

    outdir = Path("assets")
    outdir.mkdir(exist_ok=True)
    out_path = outdir / "dataloader_first_sample_grid.png"
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved visualization to: {out_path}")


if __name__ == "__main__":
    main()