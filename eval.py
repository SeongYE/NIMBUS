import argparse
import logging
import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataloader import NIMBUS
from metrics import csi, csi_4, csi_16, crps, far, fss, hss, rmse, tfpn
from unet3d import FUSION_TYPES, VARIANT_CONFIGS, build_inputs, build_model, normalize_modality, resolve_fusion, resolve_variant


CSI_M_THRESHOLDS = [16, 74, 133, 160, 181, 219]
LEAD_MINUTES = [60, 120, 180, 240, 300, 360]
METRICS = [
    "csi-16", "csi-74", "csi-133", "csi-160", "csi-181", "csi-219",
    "csi_4-16", "csi_4-74", "csi_4-133", "csi_4-160", "csi_4-181", "csi_4-219",
    "csi_16-16", "csi_16-74", "csi_16-133", "csi_16-160", "csi_16-181", "csi_16-219",
    "hss-16", "hss-74", "hss-133", "hss-160", "hss-181", "hss-219",
    "far-16", "far-74", "far-133", "far-160", "far-181", "far-219",
    "rmse", "crps", "fss",
]


class MetricEvaluator:
    def __init__(self, metric_names):
        self.metric_names = metric_names
        self.metric_holder = {name: self.init_metric(name) for name in metric_names}
        self.batch_count = 0

    def init_metric(self, name):
        base, _, suffix = name.partition("-")
        threshold = float(suffix) / 255.0 if suffix.isdigit() else None
        if base in {"csi", "far", "hss"}: return [tfpn, np.zeros(4, dtype=np.float64), {"threshold": threshold}]
        if base == "csi_4": return [tfpn, np.zeros(4, dtype=np.float64), {"threshold": threshold, "radius": 4}]
        if base == "csi_16": return [tfpn, np.zeros(4, dtype=np.float64), {"threshold": threshold, "radius": 16}]
        return [globals()[base], 0.0, {}]

    def update(self, y_pred, y_true):
        self.batch_count += 1
        for func, acc, kwargs in self.metric_holder.values():
            value = func(y_pred, y_true, **kwargs)
            if isinstance(value, (list, tuple, np.ndarray)): acc += np.array(value)
            elif isinstance(value, torch.Tensor): acc += value.detach().cpu().item()
            else: acc += value

    def compute(self):
        result = {}
        for name, (func, acc, _) in self.metric_holder.items():
            base = name.split("-")[0]
            if func is tfpn: result[name] = globals()[base.split("_")[0]](*list(acc))
            else: result[name] = acc / self.batch_count if self.batch_count else 0.0
        result["csi_m_p1"] = float(np.mean([result[f"csi-{t}"] for t in CSI_M_THRESHOLDS]))
        result["csi_m_p4"] = float(np.mean([result[f"csi_4-{t}"] for t in CSI_M_THRESHOLDS]))
        result["csi_m_p16"] = float(np.mean([result[f"csi_16-{t}"] for t in CSI_M_THRESHOLDS]))
        result["hss_mean"] = float(np.mean([result[f"hss-{t}"] for t in CSI_M_THRESHOLDS]))
        result["far_mean"] = float(np.mean([result[f"far-{t}"] for t in CSI_M_THRESHOLDS]))
        return result


def make_dataloader(dataset, batch_size, num_workers):
    kwargs = {"dataset": dataset, "batch_size": batch_size, "shuffle": False, "num_workers": num_workers, "pin_memory": torch.cuda.is_available()}
    if num_workers > 0: kwargs["persistent_workers"] = True; kwargs["prefetch_factor"] = 2
    return DataLoader(**kwargs)


def build_run_name(modality: str, variant: str, fusion: str) -> str:
    if fusion == "concat": return f"{'unet3d' if variant == 'baseline' else f'unet3d_{variant}'}_{modality}"
    return f"fusion_{fusion}_{modality}"


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate NIMBUS models.")
    parser.add_argument("--modality", type=str, default="r")
    parser.add_argument("--fusion", type=str, default="concat", help=f"Available: {', '.join(sorted(FUSION_TYPES))}")
    parser.add_argument("--variant", type=str, default="", help=f"Available: {', '.join(sorted(VARIANT_CONFIGS))}")
    parser.add_argument("--split", type=str, default="test", choices=["train", "test"])
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--base-channels", type=int, default=64)
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--exp-name", type=str, default="")
    parser.add_argument("--checkpoint", type=str, default="")
    base_dir = Path(__file__).resolve().parent
    parser.add_argument("--checkpoint-root", type=str, default=str(base_dir / "checkpoints"))
    parser.add_argument("--log-root", type=str, default=str(base_dir / "eval_log"))
    return parser.parse_args()


def setup_logger(log_file):
    os.makedirs(os.path.dirname(log_file) or ".", exist_ok=True)
    logging.basicConfig(level=logging.INFO, handlers=[logging.FileHandler(log_file, mode="w"), logging.StreamHandler()], format="[%(asctime)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S", force=True)


def main():
    args = parse_args()
    args.modality = normalize_modality(args.modality)
    args.fusion = resolve_fusion(args.fusion)
    args.variant = resolve_variant(args.variant)
    if not args.exp_name: args.exp_name = build_run_name(args.modality, args.variant, args.fusion)
    if not args.checkpoint: args.checkpoint = os.path.join(args.checkpoint_root, args.exp_name, f"{args.exp_name}_best.pth")
    args.log_file = os.path.join(args.log_root, f"{args.exp_name}.log")

    setup_logger(args.log_file)
    logging.info(f"Split      : {args.split}")
    logging.info(f"Modality   : {args.modality}")
    logging.info(f"Fusion     : {args.fusion}")
    logging.info(f"Variant    : {args.variant}")
    logging.info(f"Checkpoint : {args.checkpoint}")
    logging.info(f"Log file   : {args.log_file}")

    device = torch.device(args.device)
    dataset = NIMBUS(task=args.split)
    dataloader = make_dataloader(dataset, args.batch_size, args.num_workers)
    model = build_model(modality=args.modality, variant=args.variant, fusion=args.fusion, out_channels=1, t_in=6, t_out=6, base_channels=args.base_channels).to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    model.eval()

    evaluators = [MetricEvaluator(METRICS) for _ in range(6)]
    with torch.no_grad():
        for x_radar, x_sat, x_nwp, y, *_ in tqdm(dataloader, desc=f"Evaluating {args.split}"):
            inputs = build_inputs(x_radar, x_sat, x_nwp, args.modality, as_dict=args.fusion != "concat")
            if isinstance(inputs, dict): inputs = {k: v.float().to(device) for k, v in inputs.items()}
            else: inputs = inputs.float().to(device)
            preds = model(inputs).clamp(0.0, 1.0)
            gts = y.float().to(device)
            for i, evaluator in enumerate(evaluators): evaluator.update(preds[:, i:i + 1], gts[:, i:i + 1])

    logging.info("=========================================")
    logging.info("Lead-Time Evaluation Results")
    logging.info("=========================================")
    mean_rows = []
    for i, evaluator in enumerate(evaluators):
        metrics = evaluator.compute()
        mean_rows.append(metrics)
        logging.info(f"[lead_{i + 1}] (+{LEAD_MINUTES[i]} min)")
        logging.info(f"[lead_{i + 1}] CSI-M P1={metrics['csi_m_p1']:.6f}, P4={metrics['csi_m_p4']:.6f}, P16={metrics['csi_m_p16']:.6f}")
        logging.info(f"[lead_{i + 1}] CSI@16={metrics['csi-16']:.6f}, CSI@160={metrics['csi-160']:.6f}, CSI@219={metrics['csi-219']:.6f}")
        logging.info(f"[lead_{i + 1}] RMSE={metrics['rmse']:.6f}, CRPS={metrics['crps']:.6f}, FSS={metrics['fss']:.6f}, HSS(mean)={metrics['hss_mean']:.6f}, FAR(mean)={metrics['far_mean']:.6f}")

    logging.info("=========================================")
    logging.info("Mean Over T+1 ... T+6")
    logging.info("=========================================")
    logging.info(
        "CSI-M P1=%.6f, P4=%.6f, P16=%.6f, CSI@16=%.6f, CSI@160=%.6f, CSI@219=%.6f, RMSE=%.6f, CRPS=%.6f, FSS=%.6f, HSS(mean)=%.6f, FAR(mean)=%.6f",
        np.mean([m["csi_m_p1"] for m in mean_rows]),
        np.mean([m["csi_m_p4"] for m in mean_rows]),
        np.mean([m["csi_m_p16"] for m in mean_rows]),
        np.mean([m["csi-16"] for m in mean_rows]),
        np.mean([m["csi-160"] for m in mean_rows]),
        np.mean([m["csi-219"] for m in mean_rows]),
        np.mean([m["rmse"] for m in mean_rows]),
        np.mean([m["crps"] for m in mean_rows]),
        np.mean([m["fss"] for m in mean_rows]),
        np.mean([m["hss_mean"] for m in mean_rows]),
        np.mean([m["far_mean"] for m in mean_rows]),
    )


if __name__ == "__main__":
    main()
