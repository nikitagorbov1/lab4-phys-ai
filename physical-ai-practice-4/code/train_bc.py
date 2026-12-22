import json
"""Обучение BC-модели (CNN + MLP) на LeRobotDataset v3.0.

Запуск:
    python3 train_bc.py --train_dir dataset/train_1k --eval_dir dataset/eval --exp_name bc_1k --epochs 100 --batch_size 64 --lr 1e-4
    python3 train_bc.py --train_dir dataset/train_10k --eval_dir dataset/eval --exp_name bc_10k --epochs 100 --batch_size 64 --lr 1e-4
"""

import argparse
import os
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.utils.tensorboard import SummaryWriter

from model import BCPolicy



def train_step(
    model,
    optimizer,
    obs_batch,
    action_batch,
    proprio_batch=None,
):
    optimizer.zero_grad()

    if proprio_batch is None:
        pred = model(obs_batch)
    elif obs_batch is None:
        pred = model(proprio=proprio_batch)
    else:
        pred = model(obs=obs_batch, proprio=proprio_batch)

    loss = nn.functional.mse_loss(pred, action_batch)

    loss.backward()
    optimizer.step()

    return loss.item()


def parse_args():
    parser = argparse.ArgumentParser(description="Обучение BC-модели")
    parser.add_argument("--train_dir", type=str, required=True,
                        help="Корень тренировочного LeRobotDataset")
    parser.add_argument("--eval_dir", type=str, required=True,
                        help="Корень eval LeRobotDataset")
    parser.add_argument("--exp_name", type=str, required=True,
                        help="Название эксперимента (bc_1k, bc_10k)")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--obs_mode",
        choices=["image", "both", "proprio"],
        default="image",
        help="Наблюдения BC-политики: image, both или proprio",
    )
    parser.add_argument(
        "--proprio_encoder_type",
        choices=["mlp", "identity"],
        default="mlp",
        help="Ablation proprio: MLP или прямая конкатенация после нормализации",
    )
    parser.add_argument("--episodes_file", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default="logs")
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()



class EpisodeDataset(Dataset):

    def __init__(self, data_dir, obs_mode="image", episodes=None):
        from lerobot.datasets.lerobot_dataset import LeRobotDataset

        if obs_mode not in {"image", "both", "proprio"}:
            raise ValueError("Неверный obs_mode")

        self.obs_mode = obs_mode

        self.dataset = LeRobotDataset(
            repo_id="local/practice4",
            root=data_dir,
            video_backend="torchcodec",
            episodes=episodes,
        )

        print(
            f"Loaded {self.dataset.meta.total_episodes} episodes, "
            f"{len(self)} steps from {data_dir}"
        )

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):

        # Для proprio-only не декодируем видео
        if self.obs_mode == "proprio":
            sample = self.dataset.hf_dataset[idx]
        else:
            sample = self.dataset[idx]

        result = {
            "action": torch.as_tensor(
                sample["action"], dtype=torch.float32
            )
        }

        if self.obs_mode in {"image", "both"}:
            result["image"] = sample[
                "observation.images.front"
            ].to(torch.float32)

        if self.obs_mode in {"proprio", "both"}:
            result["proprio"] = torch.as_tensor(
                sample["observation.proprio"],
                dtype=torch.float32
            )

        return result




def compute_proprio_stats(dataset):

    if isinstance(dataset, EpisodeDataset):
        column = dataset.dataset.hf_dataset["observation.proprio"]
    else:
        column = (
            dataset[i]["proprio"]
            for i in range(len(dataset))
        )

    values = torch.stack([
        torch.as_tensor(row, dtype=torch.float32)
        for row in column
    ])

    mean = values.mean(dim=0)
    std = values.std(dim=0, unbiased=False)

    return mean, std


def evaluate(model, eval_loader, criterion, device):

    model.eval()
    total_loss = 0.0
    n_batches = 0

    with torch.no_grad():

        for batch in eval_loader:

            obs = batch.get("image")
            proprio = batch.get("proprio")

            if obs is not None:
                obs = obs.to(device)

            if proprio is not None:
                proprio = proprio.to(device)

            actions = batch["action"].to(device)

            pred = model(obs=obs, proprio=proprio)

            loss = criterion(pred, actions)

            total_loss += loss.item()
            n_batches += 1

    return total_loss / max(n_batches, 1)


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    episodes = None
    if args.episodes_file:
        with open(args.episodes_file) as f:
            episodes = json.load(f)

    train_dataset = EpisodeDataset(
        args.train_dir,
        obs_mode=args.obs_mode,
        episodes=episodes
    )
    eval_dataset = EpisodeDataset(args.eval_dir, obs_mode=args.obs_mode)

    # TODO (Практика 4):
    #   - если режим использует proprio, вычислите mean/std только по train_dataset;
    #   - создайте BCPolicy с соответствующими use_image/use_proprio,
    #     статистиками и args.proprio_encoder_type.

    pin = (device == "cuda")
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=pin, drop_last=True,
    )
    eval_loader = DataLoader(
        eval_dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=pin,
    )


    use_image = args.obs_mode in {"image", "both"}
    use_proprio = args.obs_mode in {"proprio", "both"}

    proprio_mean = None
    proprio_std = None

    if use_proprio:
        proprio_mean, proprio_std = compute_proprio_stats(
            train_dataset
        )

        print("Proprio mean:", proprio_mean)
        print("Proprio std:", proprio_std)

    model = BCPolicy(
        action_dim=8,
        use_image=use_image,
        use_proprio=use_proprio,
        proprio_mean=proprio_mean,
        proprio_std=proprio_std,
        proprio_encoder_type=args.proprio_encoder_type
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.MSELoss()

    log_dir = os.path.join(args.output_dir, args.exp_name)
    ckpt_dir = os.path.join(args.output_dir, args.exp_name, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    writer = SummaryWriter(log_dir=log_dir)

    best_eval_loss = float("inf")
    best_epoch = 0
    start_epoch = 1
    last_path = os.path.join(ckpt_dir, "last.pt")

    if args.resume and os.path.exists(last_path):
        checkpoint = torch.load(
            last_path, map_location=device, weights_only=True
        )
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        start_epoch = checkpoint["epoch"] + 1
        best_eval_loss = checkpoint["best_eval_loss"]
        best_epoch = checkpoint["best_epoch"]
        print(f"Resuming from epoch {start_epoch}")

    if start_epoch > args.epochs:
        print("Training already completed")
        writer.close()
        return

    print(f"\nОбучение: {args.exp_name}")
    print(f"  Train: {len(train_dataset)} steps | Eval: {len(eval_dataset)} steps")
    print(f"  Epochs: {args.epochs} | Batch: {args.batch_size} | LR: {args.lr}")
    print()

    for epoch in range(start_epoch, args.epochs + 1):
        torch.manual_seed(args.seed + epoch)
        np.random.seed(args.seed + epoch)
        t0 = time.time()

        model.train()
        train_loss_sum = 0.0
        n_batches = 0
        for batch in train_loader:

            obs = batch.get("image")
            proprio = batch.get("proprio")

            if obs is not None:
                obs = obs.to(device)

            if proprio is not None:
                proprio = proprio.to(device)

            actions = batch["action"].to(device)

            loss_value = train_step(
                model,
                optimizer,
                obs,
                actions,
                proprio_batch=proprio
            )
            train_loss_sum += loss_value
            n_batches += 1

        train_loss = train_loss_sum / max(n_batches, 1)
        eval_loss = evaluate(model, eval_loader, criterion, device)

        writer.add_scalar("train/loss", train_loss, epoch)
        writer.add_scalar("eval/loss", eval_loss, epoch)

        improved = eval_loss < best_eval_loss

        if improved:
            best_eval_loss = eval_loss
            best_epoch = epoch

        checkpoint = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "eval_loss": eval_loss,
            "train_loss": train_loss,
            "obs_mode": args.obs_mode,
            "proprio_encoder_type": args.proprio_encoder_type,
            "best_eval_loss": best_eval_loss,
            "best_epoch": best_epoch,
        }

        if improved:
            best_path = os.path.join(ckpt_dir, "best.pt")
            torch.save(checkpoint, best_path + ".tmp")
            os.replace(best_path + ".tmp", best_path)

        torch.save(checkpoint, last_path + ".tmp")
        os.replace(last_path + ".tmp", last_path)
        writer.flush()

        elapsed = time.time() - t0
        print(f"Epoch {epoch:3d}/{args.epochs} | "
              f"train_loss: {train_loss:.4f} | eval_loss: {eval_loss:.4f} | "
              f"{elapsed:.0f}s")

    writer.close()

    print()
    print(f"Checkpoint saved: {ckpt_dir}/last.pt")
    print(f"Best checkpoint: {ckpt_dir}/best.pt (epoch {best_epoch}, eval_loss={best_eval_loss:.4f})")


if __name__ == "__main__":
    main()
