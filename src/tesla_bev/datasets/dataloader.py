from torch.utils.data import DataLoader


def nuscenes_collate_fn(batch):
    images = [item["images"] for item in batch]
    scene_names = [item["scene_name"] for item in batch]
    locations = [item["location"] for item in batch]
    sample_tokens = [item["sample_token"] for item in batch]
    timestamps = [item["timestamp"] for item in batch]
    num_annotations = [item["num_annotations"] for item in batch]
    annotation_summaries = [item["annotation_summary"] for item in batch]
    camera_paths = [item["camera_paths"] for item in batch]

    import torch
    images = torch.stack(images, dim=0)  # [B, 6, 3, H, W]

    return {
        "images": images,
        "scene_names": scene_names,
        "locations": locations,
        "sample_tokens": sample_tokens,
        "timestamps": timestamps,
        "num_annotations": num_annotations,
        "annotation_summaries": annotation_summaries,
        "camera_paths": camera_paths,
    }


def build_dataloader(dataset, batch_size=4, shuffle=False, num_workers=0):
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=nuscenes_collate_fn,
        pin_memory=True,
    )