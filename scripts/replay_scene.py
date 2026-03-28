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


def get_scene_samples(nusc: NuScenes, first_sample_token: str):
    samples = []
    token = first_sample_token

    while token:
        sample = nusc.get("sample", token)
        samples.append(sample)
        token = sample["next"]

    return samples


def render_multicam_grid(nusc: NuScenes, sample: dict, scene_name: str, frame_idx: int):
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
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

    plt.suptitle(
        f"{scene_name} | frame {frame_idx} | timestamp {sample['timestamp']}",
        fontsize=14
    )
    plt.tight_layout()

    frame_path = OUTDIR / f"frame_{frame_idx:03d}.png"
    plt.savefig(frame_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return frame_path


def build_video(frame_paths, output_path, fps=2):
    first_frame = cv2.imread(str(frame_paths[0]))
    height, width, _ = first_frame.shape

    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height)
    )

    for frame_path in frame_paths:
        frame = cv2.imread(str(frame_path))
        writer.write(frame)

    writer.release()


def main():
    nusc = NuScenes(version=VERSION, dataroot=str(DATAROOT), verbose=True)

    scene = nusc.scene[0]
    scene_name = scene["name"]
    samples = get_scene_samples(nusc, scene["first_sample_token"])

    print(f"Rendering replay for {scene_name}")
    print(f"Total samples in scene: {len(samples)}")

    frame_paths = []
    max_frames = min(12, len(samples))

    for idx in range(max_frames):
        frame_path = render_multicam_grid(nusc, samples[idx], scene_name, idx)
        frame_paths.append(frame_path)
        print(f"Saved frame {idx}: {frame_path}")

    video_path = OUTDIR / f"{scene_name}_replay.mp4"
    build_video(frame_paths, video_path, fps=2)
    print(f"Saved replay video: {video_path}")


if __name__ == "__main__":
    main()