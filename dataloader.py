import os
from datetime import datetime, timedelta, timezone

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

import matplotlib as mpl

KST = timezone(timedelta(hours=9))
UTC = timezone.utc
TS_FMT = "%Y%m%d%H%M"

def kr_cmap():
    cmap = mpl.colors.ListedColormap(
        np.array(
            [
                [242, 242, 242],
                [151, 212, 251],
                [36, 135, 226],
                [62, 93, 220],
                [55, 211, 58],
                [149, 246, 141],
                [255, 232, 115],
                [255, 166, 80],
                [250, 102, 50],
                [217, 50, 30],
            ],
            dtype=np.float32,
        )
        / 255
    )
    cmap.set_bad([0, 0, 0, 0.3])

    bounds = np.array([0.0, 16.0, 52.0, 127.0, 160.0, 186.0, 198.0, 219.0, 228.0, 244.0, 255.0])
    norm = mpl.colors.BoundaryNorm(boundaries=bounds, ncolors=len(cmap.colors))
    return cmap, norm

def shift_ts12(ts12: str, minutes: int = 0, hours: int = 0) -> str:
    dt = datetime.strptime(ts12, TS_FMT)
    dt = dt + timedelta(minutes=minutes, hours=hours)
    return dt.strftime(TS_FMT)


def kst_to_utc_ts12(ts12_kst: str) -> str:
    dt_kst = datetime.strptime(ts12_kst, TS_FMT).replace(tzinfo=KST)
    return dt_kst.astimezone(UTC).strftime(TS_FMT)


class NIMBUS(Dataset):
    def __init__(
        self,
        radar_root: str = "./data/hsp",
        sat_root: str = "./data/sat",
        nwp500_root: str = "./data/nwp_500",
        nwp850_root: str = "./data/nwp_850",
        timestamps_npz: str | None = None,
        sat_fallback_hours: int = 6,
        nwp_fallback_hours: int = 6,
        task: str | None = None,
    ):

        if timestamps_npz is None:
            timestamps_npz = "./data/test_timestamps.npz" if task == "test" else "./data/train_timestamps.npz"

        self.radar_root = radar_root
        self.sat_root = sat_root
        self.nwp500_root = nwp500_root
        self.nwp850_root = nwp850_root
        self.timestamps_npz = timestamps_npz
        self.sat_fallback_hours = sat_fallback_hours
        self.nwp_fallback_hours = nwp_fallback_hours
        self.task = task

        data = np.load(self.timestamps_npz, allow_pickle=True)
        if "input_start_ts6" not in data or "output_start_ts6" not in data:
            raise KeyError(
                f"{self.timestamps_npz} must contain both 'input_start_ts6' and 'output_start_ts6'. "
                f"Found keys: {list(data.files)}"
            )

        self.input_start_ts12 = data["input_start_ts6"].astype(str)
        self.output_start_ts12 = data["output_start_ts6"].astype(str)

        self.radar_input_offsets = [10 * k for k in range(6)]
        self.radar_output_offsets = [60 * k for k in range(6)]
        self.hourly_offsets = [5, 4, 3, 2, 1, 0]

        print(f"Loaded {len(self.input_start_ts12)} samples from {self.timestamps_npz}")

    def __len__(self):
        return len(self.input_start_ts12)

    def _radar_path(self, ts12: str):
        return os.path.join(self.radar_root, f"RDR_CMP_HSP_PUB_{ts12}.npy")

    def _sat_path(self, ts12_utc: str):
        return os.path.join(self.sat_root, f"sat_{ts12_utc}.npy")

    def _nwp_path(self, root: str, ts12_utc: str):
        return os.path.join(root, f"um_{ts12_utc}.npy")

    def _load_radar(self, ts12: str) -> np.ndarray:
        path = self._radar_path(ts12)
        if not os.path.exists(path):
            raise FileNotFoundError(f"Radar file not found: {path}")
        return np.load(path)

    def _load_sat(self, ts12_utc: str) -> np.ndarray:
        for h in range(self.sat_fallback_hours + 1):
            path = self._sat_path(shift_ts12(ts12_utc, hours=-h))
            if os.path.exists(path):
                return np.load(path)
        raise FileNotFoundError(f"No satellite file found within {self.sat_fallback_hours} hours for {ts12_utc}")

    def _load_nwp(self, root: str, ts12_utc: str) -> np.ndarray:
        for h in range(self.nwp_fallback_hours + 1):
            path = self._nwp_path(root, shift_ts12(ts12_utc, hours=-h))
            if os.path.exists(path):
                return np.load(path)
        raise FileNotFoundError(f"No NWP file found within {self.nwp_fallback_hours} hours for {ts12_utc} in {root}")

    def _load_nwp_pair(self, ts12_utc: str) -> np.ndarray:
        nwp500 = self._load_nwp(self.nwp500_root, ts12_utc).astype(np.float32)
        nwp850 = self._load_nwp(self.nwp850_root, ts12_utc).astype(np.float32)
        return np.concatenate([nwp500, nwp850], axis=0)

    def __getitem__(self, idx):
        idx = int(idx)
        t0_kst = self.input_start_ts12[idx]
        t6_kst = self.output_start_ts12[idx]

        x_radar = np.stack(
            [self._load_radar(shift_ts12(t0_kst, minutes=dt)) for dt in self.radar_input_offsets],
            axis=0,
        ).astype(np.float32)
        x_radar = x_radar[:, ::-1, :].copy()
        x_radar = x_radar[:, None, :, :] / 255.0

        y = np.stack(
            [self._load_radar(shift_ts12(t6_kst, minutes=dt)) for dt in self.radar_output_offsets],
            axis=0,
        ).astype(np.float32)
        y = y[:, ::-1, :].copy()
        y = y[:, None, :, :] / 255.0

        t5_kst = shift_ts12(t0_kst, minutes=50)
        t5_utc = kst_to_utc_ts12(t5_kst)

        x_sat = np.stack(
            [self._load_sat(shift_ts12(t5_utc, hours=-h)) for h in self.hourly_offsets],
            axis=0,
        ).astype(np.float32)
        x_sat = x_sat / 255.0

        x_nwp = np.stack(
            [self._load_nwp_pair(shift_ts12(t5_utc, hours=-h)) for h in self.hourly_offsets],
            axis=0,
        ).astype(np.float32)

        x_radar = torch.from_numpy(x_radar)
        x_sat = torch.from_numpy(x_sat)
        x_nwp = torch.from_numpy(x_nwp)
        y = torch.from_numpy(y)

        return x_radar, x_sat, x_nwp, y, t0_kst, t6_kst


if __name__ == "__main__":
    dataset = NIMBUS(task="train")
    # dataset = NIMBUS(task="test")
    print("len =", len(dataset))

    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)
    for x_radar, x_sat, x_nwp, y, t0_kst, t6_kst in loader:
        print("radar:", x_radar.shape, x_radar.max(), x_radar.min())
        print("sat:", x_sat.shape, x_sat.max(), x_sat.min())
        print("nwp:", x_nwp.shape, x_nwp.max(), x_nwp.min())
        print("y:", y.shape, y.max(), y.min())
        print("Time(KST):", t0_kst, t6_kst)
        break
