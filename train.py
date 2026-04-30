import argparse
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataloader import NIMBUS
from metrics import csi, tfpn
from unet3d import FUSION_TYPES, VARIANT_CONFIGS, build_inputs, build_model, get_input_channels, normalize_modality, resolve_fusion, resolve_variant


CSI_THRESHOLDS = [16, 160, 219]


class MetricEvaluator:
    def __init__(self, metric_names):
        self.metric_holder = {name: self.init_metric(name) for name in metric_names}
        self.batch_count = 0

    def init_metric(self, name):
        base, _, suffix = name.partition("-")
        threshold = float(suffix) / 255.0 if suffix.isdigit() else None
        return [tfpn, np.zeros(4, dtype=np.float64), {"threshold": threshold}] if base == "csi" else None

    def update(self, y_pred, y_true):
        self.batch_count += 1
        for func, acc, kwargs in self.metric_holder.values(): acc += np.array(func(y_pred, y_true, **kwargs))

    def compute(self):
        return {name: csi(*list(acc)) for name, (_, acc, _) in self.metric_holder.items()}


def summarize_val_csi(evaluators):
    metrics = [evaluator.compute() for evaluator in evaluators]
    return {f"CSI@{t}": float(np.mean([metric[f"csi-{t}"] for metric in metrics])) for t in CSI_THRESHOLDS}


def visualize(inputs, preds, gts, save_path):
    import matplotlib.pyplot as plt

    sample_in = inputs[0, :, 0].cpu().numpy()
    sample_pred = preds[0, :, 0].cpu().numpy()
    sample_gt = gts[0, :, 0].cpu().numpy()
    fig, axes = plt.subplots(3, 6, figsize=(18, 9))
    for t in range(6):
        axes[0, t].imshow(sample_in[t], cmap="gray", vmin=0, vmax=1)
        axes[1, t].imshow(sample_pred[t], cmap="gray", vmin=0, vmax=1)
        axes[2, t].imshow(sample_gt[t], cmap="gray", vmin=0, vmax=1)
        axes[0, t].set_title(f"t={t + 1}")
    for i, label in enumerate(["Input", "Pred", "GT"]):
        axes[i, 0].set_ylabel(label, fontsize=13)
    for ax in axes.flatten():
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(save_path, dpi=100)
    plt.close()


def seed_everything(seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def make_dataloader(dataset, batch_size, shuffle, num_workers):
    loader_kwargs = {"dataset": dataset, "batch_size": batch_size, "shuffle": shuffle, "num_workers": num_workers, "pin_memory": torch.cuda.is_available()}
    if num_workers > 0:
        loader_kwargs["persistent_workers"] = True; loader_kwargs["prefetch_factor"] = 2
    return DataLoader(**loader_kwargs)


def parse_args():
    parser = argparse.ArgumentParser(description="Train 3D UNet for NIMBUS.")
    parser.add_argument("--modality", type=str, default="r")
    parser.add_argument("--fusion", type=str, default="concat", help=f"Fusion type. Available: {', '.join(sorted(FUSION_TYPES))}")
    parser.add_argument("--variant", type=str, default="", help=f"Encoder variant. Empty means baseline. Available: {', '.join(sorted(VARIANT_CONFIGS))}")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--save-every", type=int, default=10)
    parser.add_argument("--base-channels", type=int, default=64)
    parser.add_argument("--exp-name", type=str, default="")

    base_dir = Path(__file__).resolve().parent
    parser.add_argument("--checkpoint-root", type=str, default=str(base_dir / "checkpoints"))
    parser.add_argument("--viz-root", type=str, default=str(base_dir / "viz"))
    return parser.parse_args()


def build_run_name(modality: str, variant: str, fusion: str) -> str:
    if fusion == "concat":
        prefix = "unet3d" if variant == "baseline" else f"unet3d_{variant}"
        return f"{prefix}_{modality}"
    return f"fusion_{fusion}_{modality}"


def select_viz_input(model_inputs, fusion: str):
    return model_inputs[:, :, :1].cpu() if fusion == "concat" else model_inputs["r"].cpu()


def main():
    args = parse_args()
    args.modality = normalize_modality(args.modality)
    args.fusion = resolve_fusion(args.fusion)
    args.variant = resolve_variant(args.variant)
    seed_everything(args.seed)

    if not args.exp_name:
        args.exp_name = build_run_name(args.modality, args.variant, args.fusion)

    args.checkpoint_dir = os.path.join(args.checkpoint_root, args.exp_name)
    args.viz_dir = os.path.join(args.viz_root, args.exp_name)
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    os.makedirs(args.viz_dir, exist_ok=True)

    config_path = os.path.join(args.checkpoint_dir, f"{args.exp_name}_config.json")
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2, ensure_ascii=False)

    ds_train = NIMBUS(task="train")
    ds_val = NIMBUS(task="test")

    train_loader = make_dataloader(ds_train, args.batch_size, True, args.num_workers)
    val_loader = make_dataloader(ds_val, args.batch_size, False, args.num_workers)

    device = torch.device(args.device)
    model = build_model(modality=args.modality, variant=args.variant, fusion=args.fusion, out_channels=1, t_in=6, t_out=6, base_channels=args.base_channels).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    criterion = nn.MSELoss()

    best_val_loss = float("inf")
    best_path = os.path.join(args.checkpoint_dir, f"{args.exp_name}_best.pth")
    best_loss_path = ""
    last_path = os.path.join(args.checkpoint_dir, f"{args.exp_name}_last.pth")

    print(f"Using device: {device}")
    print(f"Training modality: {args.modality} | in_channels={get_input_channels(args.modality)} | fusion={args.fusion} | variant={args.variant}")

    for epoch in range(args.epochs):
        model.train()
        train_loss = 0.0

        train_pbar = tqdm(train_loader, desc=f"Epoch [{epoch + 1}/{args.epochs}] Train")
        for batch in train_pbar:
            x_radar, x_sat, x_nwp, y, *_ = batch
            inputs = build_inputs(x_radar, x_sat, x_nwp, args.modality, as_dict=args.fusion != "concat")
            if isinstance(inputs, dict):
                inputs = {k: v.float().to(device) for k, v in inputs.items()}
            else:
                inputs = inputs.float().to(device)
            gts = y.float().to(device)

            optimizer.zero_grad()
            preds = model(inputs)
            loss = criterion(preds, gts)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            train_pbar.set_postfix(loss=f"{loss.item():.6f}")

        train_loss /= len(train_loader)
        scheduler.step()

        model.eval()
        val_loss = 0.0
        lead_evaluators = [MetricEvaluator([f"csi-{t}" for t in CSI_THRESHOLDS]) for _ in range(6)]
        viz_inputs, viz_preds, viz_gts = None, None, None

        with torch.no_grad():
            val_pbar = tqdm(val_loader, desc=f"Epoch [{epoch + 1}/{args.epochs}] Val")
            for batch in val_pbar:
                x_radar, x_sat, x_nwp, y, *_ = batch
                inputs = build_inputs(x_radar, x_sat, x_nwp, args.modality, as_dict=args.fusion != "concat")
                if isinstance(inputs, dict):
                    inputs = {k: v.float().to(device) for k, v in inputs.items()}
                else:
                    inputs = inputs.float().to(device)
                gts = y.float().to(device)

                preds = model(inputs).clamp(0.0, 1.0)
                loss = criterion(preds, gts)
                val_loss += loss.item()
                for i, evaluator in enumerate(lead_evaluators): evaluator.update(preds[:, i:i + 1], gts[:, i:i + 1])

                if viz_inputs is None:
                    viz_inputs = select_viz_input(inputs, args.fusion)
                    viz_preds = preds.cpu()
                    viz_gts = gts.cpu()

        val_loss /= len(val_loader)
        csi = summarize_val_csi(lead_evaluators)

        print(f"\nEpoch [{epoch + 1}/{args.epochs}] Train {train_loss:.6f} | Val {val_loss:.6f}\nCSI@16  : {csi['CSI@16']:.4f} | CSI@160 : {csi['CSI@160']:.4f} | CSI@219 : {csi['CSI@219']:.4f}\n")

        viz_path = os.path.join(args.viz_dir, f"{args.exp_name}_epoch_{epoch + 1:03d}.png")
        visualize(viz_inputs, viz_preds, viz_gts, viz_path)

        torch.save(model.state_dict(), last_path)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), best_path)
            if best_loss_path and os.path.exists(best_loss_path): os.remove(best_loss_path)
            best_loss_path = os.path.join(args.checkpoint_dir, f"{args.exp_name}_best_loss_{best_val_loss:.6f}.pth")
            torch.save(model.state_dict(), best_loss_path)
            print(f"Saved best model to {best_path} and {best_loss_path}")

        if args.save_every > 0 and (epoch + 1) % args.save_every == 0:
            epoch_path = os.path.join(args.checkpoint_dir, f"{args.exp_name}_epoch_{epoch + 1:03d}_loss_{val_loss:.6f}.pth")
            torch.save(model.state_dict(), epoch_path)

        if epoch + 1 == 50:
            print("Reached epoch 50. Stopping training early.")
            break


if __name__ == "__main__":
    main()
