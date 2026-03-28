from pathlib import Path
import sys
import time

import torch
import torch.nn.functional as F
from torch.utils.data import Subset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
sys.path.append(str(SRC_ROOT))

from tesla_bev.datasets.nuscenes_dataset import NuScenesMiniDataset
from tesla_bev.datasets.dataloader import build_dataloader
from tesla_bev.models.dummy_multicam_model import DummyMultiCamRegressor
from tesla_bev.utils.config import load_yaml_config


def run_epoch(model, dataloader, optimizer, device, train: bool):
    if train:
        model.train()
    else:
        model.eval()

    total_loss = 0.0
    total_batches = 0

    for batch in dataloader:
        images = batch["images"].to(device, non_blocking=True)
        targets = torch.tensor(batch["num_annotations"], dtype=torch.float32, device=device)

        if train:
            optimizer.zero_grad()

        with torch.set_grad_enabled(train):
            preds = model(images)
            loss = F.mse_loss(preds, targets)

            if train:
                loss.backward()
                optimizer.step()

        total_loss += loss.item()
        total_batches += 1

    return total_loss / max(total_batches, 1)


def main():
    config = load_yaml_config("configs/experiment/smoke_test.yaml")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    dataset_cfg = config["dataset"]
    train_cfg = config["train"]
    model_cfg = config["model"]
    output_cfg = config["output"]

    dataset = NuScenesMiniDataset(
        manifest_path=dataset_cfg["manifest_path"],
        dataroot=dataset_cfg["dataroot"],
        image_size=tuple(dataset_cfg["image_size"]),
        return_images=dataset_cfg["return_images"],
    )

    train_indices = list(range(train_cfg["train_indices_start"], train_cfg["train_indices_end"]))
    val_indices = list(range(train_cfg["val_indices_start"], train_cfg["val_indices_end"]))

    train_dataset = Subset(dataset, train_indices)
    val_dataset = Subset(dataset, val_indices)

    train_loader = build_dataloader(
        dataset=train_dataset,
        batch_size=train_cfg["batch_size"],
        shuffle=train_cfg["shuffle_train"],
        num_workers=train_cfg["num_workers"],
    )

    val_loader = build_dataloader(
        dataset=val_dataset,
        batch_size=train_cfg["batch_size"],
        shuffle=train_cfg["shuffle_val"],
        num_workers=train_cfg["num_workers"],
    )

    model = DummyMultiCamRegressor(feat_dim=model_cfg["feat_dim"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=train_cfg["learning_rate"])

    checkpoint_dir = Path(output_cfg["checkpoint_dir"])
    checkpoint_dir.mkdir(exist_ok=True)
    best_ckpt_path = checkpoint_dir / output_cfg["checkpoint_name"]

    best_val_loss = float("inf")
    num_epochs = train_cfg["num_epochs"]

    for epoch in range(1, num_epochs + 1):
        start_time = time.time()

        train_loss = run_epoch(model, train_loader, optimizer, device, train=True)
        val_loss = run_epoch(model, val_loader, optimizer, device, train=False)

        elapsed = time.time() - start_time

        print(
            f"Epoch {epoch}/{num_epochs} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Time: {elapsed:.2f}s"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_loss": val_loss,
                    "config": config,
                },
                best_ckpt_path,
            )
            print(f"Saved best checkpoint to: {best_ckpt_path}")

    print("Smoke test training complete.")


if __name__ == "__main__":
    main()