from pathlib import Path
import mne
import scipy.io as sio

mne.set_log_level("WARNING")


def check_datasets() -> None:
    """Verify raw dataset availability and inspect basic recording metadata."""
    base = Path("data/raw")
    print("=== DATASET VERIFICATION ===\n")

    # 1. Liu et al. (2024) - Acute Stroke
    stroke_dir = base / "stroke_liu2024"
    stroke_edfs = sorted(stroke_dir.rglob("*.edf"))
    print(f"[1] Stroke (Liu 2024): {len(stroke_edfs)} .edf files found")
    if stroke_edfs:
        raw = mne.io.read_raw_edf(str(stroke_edfs[0]), preload=False)
        events = sorted(set(raw.annotations.description))
        print(f"    Sample: {stroke_edfs[0].name} | {raw.info['sfreq']} Hz | {len(raw.ch_names)} channels")
        print(f"    First 10 channels: {raw.ch_names[:10]}")
        print(f"    Event annotations: {events[:10]}")
    else:
        zips = list(stroke_dir.rglob("*.zip"))
        print(f"    WARNING: No .edf files found! Detected .zip archives: {[z.name for z in zips]}")

    print()

    # 2. PhysioNet EEGMMIDB - Healthy
    physio_dir = base / "healthy_physionet"
    physio_r04 = sorted(physio_dir.rglob("*R04.edf"))
    print(f"[2] PhysioNet (Healthy): {len(physio_r04)} subjects with R04.edf (expected: 109)")
    if physio_r04:
        raw = mne.io.read_raw_edf(str(physio_r04[0]), preload=False)
        events = sorted(set(raw.annotations.description))
        print(f"    Sample: {physio_r04[0].name} | {raw.info['sfreq']} Hz | {len(raw.ch_names)} channels")
        print(f"    First 10 channels: {raw.ch_names[:10]}")
        print(f"    Event annotations: {events}")

    print()

    # 3. BCI Competition IV-2a - Healthy
    bci_dir = base / "healthy_bci_iv_2a"
    bci_mats = sorted(bci_dir.rglob("A*.mat"))
    print(f"[3] BCI Competition IV-2a (Healthy): {len(bci_mats)} .mat files found (expected: 18)")
    if bci_mats:
        mat = sio.loadmat(str(bci_mats[0]))
        keys = [k for k in mat.keys() if not k.startswith("__")]
        print(f"    Sample: {bci_mats[0].name} | Keys: {keys}")


if __name__ == "__main__":
    check_datasets()