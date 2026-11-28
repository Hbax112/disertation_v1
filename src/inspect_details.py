from pathlib import Path
import numpy as np
import mne
import scipy.io as sio

mne.set_log_level("ERROR")

# Standard 22 EEG channels for BCI Competition IV-2a (BNCI2014_001)
BCI_IV_2A_CHANNELS = [
    "FZ", "FC3", "FC1", "FCZ", "FC2", "FC4",
    "C5", "C3", "C1", "CZ", "C2", "C4", "C6",
    "CP3", "CP1", "CPZ", "CP2", "CP4",
    "P1", "PZ", "P2", "POZ",
]


def normalize_ch(name: str) -> str:
    """Normalize EEG channel names for cross-dataset matching."""
    return name.strip().replace(".", "").upper()


def inspect_all() -> None:
    base = Path("data/raw")

    # 1. Liu et al. (2024) - Stroke
    print("=== 1. STROKE (LIU 2024) ===")
    stroke_dir = base / "stroke_liu2024"
    stroke_edfs = sorted(stroke_dir.rglob("*.edf"))
    sample_edf = stroke_edfs[0]

    # Check companion files in the same subject folder and top-level metadata
    sub_files = sorted(p.name for p in sample_edf.parent.iterdir())
    top_files = sorted(p.name for p in stroke_dir.rglob("*") if p.is_file() and p.suffix in {".tsv", ".json", ".txt", ".md"})
    print(f"Files in {sample_edf.parent.name}/: {sub_files}")
    print(f"Metadata/event files found ({len(top_files)} total), first 10: {top_files[:10]}")

    raw_stroke = mne.io.read_raw_edf(str(sample_edf), preload=True)
    print(f"All {len(raw_stroke.ch_names)} channels: {raw_stroke.ch_names}")

    # Inspect non-standard / last channels and CPz to spot trigger or reference channels
    data = raw_stroke.get_data()
    for ch_name in raw_stroke.ch_names:
        idx = raw_stroke.ch_names.index(ch_name)
        ch_data = data[idx]
        if ch_name.upper() in {"CPZ", "HEOL", "HEOR", "VEOL", "VEOR"} or idx >= 28:
            uniq = np.unique(ch_data)
            print(
                f"  Channel {ch_name:8s} | min={ch_data.min():.4g}, max={ch_data.max():.4g}, "
                f"std={ch_data.std():.4g}, unique_count={len(uniq)}"
                + (f", unique_vals={uniq[:10]}" if len(uniq) <= 15 else "")
            )

    stroke_chs = {normalize_ch(c) for c in raw_stroke.ch_names}

    # 2. PhysioNet EEGMMIDB - Healthy
    print("\n=== 2. PHYSIONET (HEALTHY) ===")
    physio_r04 = sorted((base / "healthy_physionet").rglob("*R04.edf"))[0]
    raw_physio = mne.io.read_raw_edf(str(physio_r04), preload=False)
    physio_chs = {normalize_ch(c) for c in raw_physio.ch_names}
    print(f"Total channels: {len(raw_physio.ch_names)}")
    print(f"Normalized channels: {sorted(physio_chs)}")

    # 3. BCI Competition IV-2a - Healthy
    print("\n=== 3. BCI COMPETITION IV-2A (HEALTHY) ===")
    for fname in ["A01T.mat", "A01E.mat"]:
        mat_path = next((base / "healthy_bci_iv_2a").rglob(fname))
        mat = sio.loadmat(str(mat_path), squeeze_me=True, struct_as_record=False)
        runs = mat["data"]
        print(f"{fname}: {len(runs)} runs")
        for i, run in enumerate(runs):
            fields = getattr(run, "_fieldnames", [])
            y_vals = np.unique(run.y) if hasattr(run, "y") and np.size(run.y) > 0 else []
            print(f"  Run {i}: fields={fields} | X={run.X.shape} | fs={run.fs} | trials={np.size(run.trial)} | y_unique={y_vals}")

    # 4. Cross-dataset channel intersection
    print("\n=== 4. COMMON CHANNELS ACROSS DATASETS ===")
    bci_chs = set(BCI_IV_2A_CHANNELS)
    common_all = sorted(stroke_chs & physio_chs & bci_chs)
    common_stroke_physio = sorted(stroke_chs & physio_chs)
    print(f"Common (Stroke ∩ PhysioNet): {len(common_stroke_physio)} -> {common_stroke_physio}")
    print(f"Common (All 3 datasets):     {len(common_all)} -> {common_all}")


if __name__ == "__main__":
    inspect_all()