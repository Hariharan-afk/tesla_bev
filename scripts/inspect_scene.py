from pathlib import Path
import json
from collections import Counter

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


def count_samples_in_scene(nusc: NuScenes, first_sample_token: str) -> list[dict]:
    samples = []
    token = first_sample_token

    while token:
        sample = nusc.get("sample", token)
        samples.append(sample)
        token = sample["next"]

    return samples


def summarize_sample(nusc: NuScenes, sample: dict) -> dict:
    sensor_names = list(sample["data"].keys())
    ann_tokens = sample["anns"]

    category_counter = Counter()
    for ann_token in ann_tokens:
        ann = nusc.get("sample_annotation", ann_token)
        instance = nusc.get("instance", ann["instance_token"])
        category = nusc.get("category", instance["category_token"])
        category_counter[category["name"]] += 1

    return {
        "sample_token": sample["token"],
        "timestamp": sample["timestamp"],
        "num_annotations": len(ann_tokens),
        "available_sensors": sensor_names,
        "camera_present": {cam: cam in sample["data"] for cam in CAMERAS},
        "top_categories": category_counter.most_common(10),
    }


def main():
    nusc = NuScenes(version=VERSION, dataroot=str(DATAROOT), verbose=True)

    print(f"Total scenes: {len(nusc.scene)}")
    print("-" * 80)

    for i, scene in enumerate(nusc.scene[:3]):
        log = nusc.get("log", scene["log_token"])
        
        print(f"[Scene {i}] {scene['name']}")
        print(f"Description: {scene['description']}")
        print(f"Location: {log['location']}")
        print(f"Number of samples (reported): {scene['nbr_samples']}")

        samples = count_samples_in_scene(nusc, scene["first_sample_token"])
        print(f"Number of samples (walked): {len(samples)}")

        first_summary = summarize_sample(nusc, samples[0])
        last_summary = summarize_sample(nusc, samples[-1])

        print(f"First sample timestamp: {first_summary['timestamp']}")
        print(f"Last sample timestamp:  {last_summary['timestamp']}")
        print(f"First sample annotations: {first_summary['num_annotations']}")
        print(f"Last sample annotations:  {last_summary['num_annotations']}")
        print(f"All 6 cameras present in first sample: {all(first_summary['camera_present'].values())}")
        print(f"Top categories in first sample: {first_summary['top_categories'][:5]}")
        print("-" * 80)

    first_scene = nusc.scene[0]
    first_log = nusc.get("log", first_scene["log_token"])
    first_scene_samples = count_samples_in_scene(nusc, first_scene["first_sample_token"])

    scene_export = {
        "scene_name": first_scene["name"],
        "description": first_scene["description"],
        "location": first_log["location"],
        "nbr_samples_reported": first_scene["nbr_samples"],
        "nbr_samples_walked": len(first_scene_samples),
        "samples": [summarize_sample(nusc, s) for s in first_scene_samples[:5]],
    }

    out_path = OUTDIR / "scene_0061_summary.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(scene_export, f, indent=2)

    print(f"Saved summary JSON to: {out_path}")


if __name__ == "__main__":
    main()