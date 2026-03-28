from pathlib import Path
import json
from collections import Counter

from nuscenes.nuscenes import NuScenes

DATAROOT = Path("data/raw/nuscenes")
VERSION = "v1.0-mini"
OUTDIR = Path("data/processed")
OUTDIR.mkdir(parents=True, exist_ok=True)

CAMERAS = [
    "CAM_FRONT_LEFT",
    "CAM_FRONT",
    "CAM_FRONT_RIGHT",
    "CAM_BACK_LEFT",
    "CAM_BACK",
    "CAM_BACK_RIGHT",
]


def get_scene_samples(nusc: NuScenes, first_sample_token: str):
    samples = []
    token = first_sample_token
    while token:
        sample = nusc.get("sample", token)
        samples.append(sample)
        token = sample["next"]
    return samples


def build_annotation_summary(nusc: NuScenes, ann_tokens: list[str]) -> dict:
    category_counter = Counter()

    for ann_token in ann_tokens:
        ann = nusc.get("sample_annotation", ann_token)
        instance = nusc.get("instance", ann["instance_token"])
        category = nusc.get("category", instance["category_token"])
        category_counter[category["name"]] += 1

    return dict(category_counter)


def main():
    nusc = NuScenes(version=VERSION, dataroot=str(DATAROOT), verbose=True)

    manifest = []

    for scene in nusc.scene:
        log = nusc.get("log", scene["log_token"])
        samples = get_scene_samples(nusc, scene["first_sample_token"])

        for sample_idx, sample in enumerate(samples):
            camera_paths = {}
            all_cams_present = True

            for cam in CAMERAS:
                if cam not in sample["data"]:
                    all_cams_present = False
                    continue

                sample_data = nusc.get("sample_data", sample["data"][cam])
                camera_paths[cam] = sample_data["filename"]

            ann_summary = build_annotation_summary(nusc, sample["anns"])

            record = {
                "scene_name": scene["name"],
                "scene_description": scene["description"],
                "location": log["location"],
                "scene_token": scene["token"],
                "sample_token": sample["token"],
                "sample_index_in_scene": sample_idx,
                "timestamp": sample["timestamp"],
                "camera_paths": camera_paths,
                "all_cameras_present": all_cams_present,
                "num_annotations": len(sample["anns"]),
                "annotation_summary": ann_summary,
            }
            manifest.append(record)

    out_path = OUTDIR / "nuscenes_mini_manifest.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(f"Saved manifest with {len(manifest)} records to: {out_path}")


if __name__ == "__main__":
    main()