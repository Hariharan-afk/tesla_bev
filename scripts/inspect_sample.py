from pathlib import Path

import cv2
import matplotlib.pyplot as plt
from nuscenes.nuscenes import NuScenes

DATAROOT = Path("data/raw/nuscenes")
VERSION = "v1.0-mini"
OUTDIR = Path("assets")
OUTDIR.mkdir(exist_ok=True)

CAMERAS = [
    "CAM_FRONT_LEFT",
    "CAM_FRONT",
    "CAM_FRONT_RIGHT",
    "CAM_BACK_LEFT",
    "CAM_BACK",
    "CAM_BACK_RIGHT",
]


def load_first_sample(nusc: NuScenes):
    first_scene = nusc.scene[0]
    first_sample_token = first_scene["first_sample_token"]
    return nusc.get("sample", first_sample_token), first_scene


def main():
    nusc = NuScenes(version=VERSION, dataroot=str(DATAROOT), verbose=True)

    sample, scene = load_first_sample(nusc)

    print(f"Scene name: {scene['name']}")
    print(f"Scene description: {scene['description']}")
    print(f"Timestamp: {sample['timestamp']}")
    print(f"Available sensors: {list(sample['data'].keys())}")
    print(f"Annotation count: {len(sample['anns'])}")

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    axes = axes.flatten()

    for ax, cam in zip(axes, CAMERAS):
        sample_data_token = sample["data"][cam]
        sample_data = nusc.get("sample_data", sample_data_token)
        img_path = DATAROOT / sample_data["filename"]

        image = cv2.imread(str(img_path))
        if image is None:
            ax.set_title(f"{cam}\nImage not found")
            ax.axis("off")
            continue

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        ax.imshow(image)
        ax.set_title(cam)
        ax.axis("off")

    plt.suptitle(f"{scene['name']} | first sample", fontsize=16)
    plt.tight_layout()

    out_path = OUTDIR / "first_multicam_grid.png"
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()