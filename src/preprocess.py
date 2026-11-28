from fractions import Fraction
from pathlib import Path
import numpy as np
import pandas as pd
import mne
import scipy.io as sio
from scipy.signal import butter, filtfilt, iirnotch, resample_poly, sosfiltfilt

mne.set_log_level("ERROR")

TARGET_SFREQ = 128
WINDOW_SEC = 4.0
TARGET_SAMPLES = int(TARGET_SFREQ * WINDOW_SEC)  # 512 samples
BANDPASS = (4.0, 38.0)

# 29 active EEG channels in Liu et al. (2024) (excluding CPz at idx 17, HEOL/HEOR at 30-31, trigger at 32)
STROKE_CH_INDICES = list(range(17)) + list(range(18, 30))
STROKE_CH_NAMES_RAW = [
    "FP1", "FP2", "Fz", "F3", "F4", "F7", "F8", "FCz", "FC3", "FC4",
    "FT7", "FT8", "Cz", "C3", "C4", "T3", "T4",
    "CP3", "CP4", "TP7", "TP8", "Pz", "P3", "P4", "T5", "T6", "Oz", "O1", "O2",
]

# Standard 22 EEG channels in BCI Competition IV-2a (BNCI2014_001)
BCI_IV_2A_CHANNELS = [
    "FZ", "FC3", "FC1", "FCZ", "FC2", "FC4",
    "C5", "C3", "C1", "CZ", "C2", "C4", "C6",
    "CP3", "CP1", "CPZ", "CP2", "CP4",
    "P1", "PZ", "P2", "POZ",
]

LEGACY_10_20_MAP = {"T3": "T7", "T4": "T8", "T5": "P7", "T6": "P8"}


def normalize_ch_name(name: str) -> str:
    """Normalize EEG channel names to uppercase 10-10 convention."""
    clean = name.strip().replace(".", "").upper()
    return LEGACY_10_20_MAP.get(clean, clean)


def filter_eeg(data: np.ndarray, sfreq: float, notch_freq: float) -> np.ndarray:
    """Apply zero-phase notch and 4-38 Hz Butterworth bandpass filter along the last axis."""
    b_notch, a_notch = iirnotch(w0=notch_freq, Q=30.0, fs=sfreq)
    filtered = filtfilt(b_notch, a_notch, data, axis=-1)
    sos = butter(N=4, Wn=BANDPASS, btype="bandpass", fs=sfreq, output="sos")
    filtered = sosfiltfilt(sos, filtered, axis=-1)
    return filtered


def resample_to_target(data: np.ndarray, orig_sfreq: float, target_sfreq: int = TARGET_SFREQ) -> np.ndarray:
    """Polyphase resampling along the last axis to target_sfreq."""
    orig_int = int(round(orig_sfreq))
    if orig_int == target_sfreq:
        return data
    ratio = Fraction(target_sfreq, orig_int)
    return resample_poly(data, up=ratio.numerator, down=ratio.denominator, axis=-1)


def preprocess_stroke_liu2024(raw_dir: Path, out_dir: Path) -> dict:
    """Preprocess Liu et al. (2024) acute stroke motor imagery dataset (50 patients)."""
    print("[1/3] Preprocessing Stroke (Liu et al., 2024)...")
    mats = sorted((raw_dir / "stroke_liu2024").rglob("sub-*_task-motor-imagery_eeg.mat"))
    ch_names = np.array([normalize_ch_name(c) for c in STROKE_CH_NAMES_RAW])
    sfreq = 500.0
    win_samples = int(WINDOW_SEC * sfreq)  # 2000 samples

    X_list, y_list, subj_list = [], [], []

    for mat_path in mats:
        subj_id = mat_path.name.split("_")[0]  # e.g., 'sub-01'
        eeg = sio.loadmat(str(mat_path), squeeze_me=True, struct_as_record=False)["eeg"]
        rawdata = np.asarray(eeg.rawdata, dtype=np.float64)  # (40, 33, 4000) in uV
        labels = np.asarray(eeg.label).ravel().astype(np.int64)  # 1=left, 2=right

        for t in range(rawdata.shape[0]):
            trial_eeg = rawdata[t, STROKE_CH_INDICES, :]  # (29, 4000)
            # Filter full 8-second trial first to avoid edge artifacts in the 4s MI window
            trial_filt = filter_eeg(trial_eeg, sfreq=sfreq, notch_freq=50.0)

            trig = rawdata[t, 32, :]
            if np.any(trig == 2):
                onset = int(np.argmax(trig == 2))
            else:
                onset = 1000  # Fallback: 2.0 s
            onset = min(max(onset, 0), trial_filt.shape[-1] - win_samples)

            mi_seg = trial_filt[:, onset : onset + win_samples]  # (29, 2000)
            mi_resamp = resample_to_target(mi_seg, orig_sfreq=sfreq)  # (29, 512)

            X_list.append(mi_resamp.astype(np.float32))
            y_list.append(labels[t] - 1)  # 0=left, 1=right
            subj_list.append(subj_id)

    X = np.stack(X_list, axis=0)
    y = np.array(y_list, dtype=np.int64)
    subjects = np.array(subj_list)

    out_path = out_dir / "stroke_liu2024.npz"
    np.savez(out_path, X=X, y=y, subjects=subjects, ch_names=ch_names, sfreq=TARGET_SFREQ)

    # Save clinical metadata table alongside processed signals
    tsv_path = next((raw_dir / "stroke_liu2024").rglob("participants.tsv"))
    meta_df = pd.read_csv(tsv_path, sep="\t")
    meta_df.to_csv(out_dir / "stroke_participants.csv", index=False)

    return {"name": "stroke_liu2024", "X": X, "y": y, "subjects": subjects, "ch_names": ch_names}


def preprocess_healthy_physionet(raw_dir: Path, out_dir: Path) -> dict:
    """Preprocess PhysioNet EEGMMIDB imagined left/right fist runs (R04, R08, R12)."""
    print("[2/3] Preprocessing Healthy (PhysioNet EEGMMIDB)...")
    physio_root = raw_dir / "healthy_physionet"
    r04_files = sorted(physio_root.rglob("*R04.edf"))
    subj_dirs = [f.parent for f in r04_files]

    canonical_chs = None
    X_list, y_list, subj_list = [], [], []
    skipped_trials = 0

    for s_dir in subj_dirs:
        subj_id = s_dir.name  # e.g., 'S001'
        for run_code in ("R04", "R08", "R12"):
            edf_path = s_dir / f"{subj_id}{run_code}.edf"
            if not edf_path.exists():
                continue

            raw = mne.io.read_raw_edf(str(edf_path), preload=True)
            sfreq = float(raw.info["sfreq"])
            norm_chs = [normalize_ch_name(c) for c in raw.ch_names]

            if canonical_chs is None:
                canonical_chs = norm_chs
            elif set(norm_chs) != set(canonical_chs):
                continue

            # Align channels to canonical order and convert Volts -> microvolts
            ch_idx = [norm_chs.index(c) for c in canonical_chs]
            data_uv = raw.get_data()[ch_idx, :] * 1e6

            data_filt = filter_eeg(data_uv, sfreq=sfreq, notch_freq=60.0)
            data_resamp = resample_to_target(data_filt, orig_sfreq=sfreq)

            for onset_sec, desc in zip(raw.annotations.onset, raw.annotations.description):
                if desc not in ("T1", "T2"):
                    continue
                start = int(round(onset_sec * TARGET_SFREQ))
                end = start + TARGET_SAMPLES
                if end > data_resamp.shape[-1]:
                    skipped_trials += 1
                    continue

                X_list.append(data_resamp[:, start:end].astype(np.float32))
                y_list.append(0 if desc == "T1" else 1)  # 0=left, 1=right
                subj_list.append(subj_id)

    X = np.stack(X_list, axis=0)
    y = np.array(y_list, dtype=np.int64)
    subjects = np.array(subj_list)
    ch_names = np.array(canonical_chs)

    out_path = out_dir / "healthy_physionet.npz"
    np.savez(out_path, X=X, y=y, subjects=subjects, ch_names=ch_names, sfreq=TARGET_SFREQ)

    if skipped_trials:
        print(f"    Note: Skipped {skipped_trials} truncated end-of-run trials (< 4.0 s).")
    return {"name": "healthy_physionet", "X": X, "y": y, "subjects": subjects, "ch_names": ch_names}


def preprocess_healthy_bci_iv_2a(raw_dir: Path, out_dir: Path) -> dict:
    """Preprocess BCI Competition IV-2a (BNCI2014_001) left vs. right hand MI trials."""
    print("[3/3] Preprocessing Healthy (BCI Competition IV-2a)...")
    mats = sorted((raw_dir / "healthy_bci_iv_2a").rglob("A*.mat"))
    ch_names = np.array(BCI_IV_2A_CHANNELS)

    X_list, y_list, subj_list, sess_list = [], [], [], []
    cue_offset_sec = 2.0  # In BNCI2014_001, trial onset is t=0s, MI cue appears at t=2.0s

    for mat_path in mats:
        stem = mat_path.stem  # e.g., 'A01T'
        subj_id = stem[:3]    # 'A01'
        session = stem[3]     # 'T' or 'E'

        runs = sio.loadmat(str(mat_path), squeeze_me=True, struct_as_record=False)["data"]
        for run in runs:
            trials = np.atleast_1d(run.trial)
            if trials.size == 0:
                continue
            labels = np.atleast_1d(run.y).astype(np.int64)
            sfreq = float(run.fs)
            win_samples = int(WINDOW_SEC * sfreq)  # 1000 samples at 250 Hz

            # First 22 columns are EEG in microvolts (last 3 are EOG)
            eeg_uv = np.asarray(run.X[:, :22], dtype=np.float64).T
            eeg_filt = filter_eeg(eeg_uv, sfreq=sfreq, notch_freq=50.0)

            for trial_idx, lbl in zip(trials, labels):
                if lbl not in (1, 2):  # Keep only left hand (1) and right hand (2)
                    continue
                # MATLAB 1-based indexing -> 0-based, plus 2.0s cue offset
                start = int(trial_idx - 1 + round(cue_offset_sec * sfreq))
                end = start + win_samples
                if start < 0 or end > eeg_filt.shape[-1]:
                    continue

                seg = eeg_filt[:, start:end]
                seg_resamp = resample_to_target(seg, orig_sfreq=sfreq)  # (22, 512)

                X_list.append(seg_resamp.astype(np.float32))
                y_list.append(int(lbl) - 1)  # 0=left, 1=right
                subj_list.append(subj_id)
                sess_list.append(session)

    X = np.stack(X_list, axis=0)
    y = np.array(y_list, dtype=np.int64)
    subjects = np.array(subj_list)
    sessions = np.array(sess_list)

    out_path = out_dir / "healthy_bci_iv_2a.npz"
    np.savez(
        out_path,
        X=X,
        y=y,
        subjects=subjects,
        sessions=sessions,
        ch_names=ch_names,
        sfreq=TARGET_SFREQ,
    )
    return {"name": "healthy_bci_iv_2a", "X": X, "y": y, "subjects": subjects, "ch_names": ch_names}


def print_summary(datasets: list[dict]) -> None:
    """Print integrity checks and cross-dataset channel overlap."""
    print("\n=== PREPROCESSING SUMMARY ===")
    for ds in datasets:
        X, y, subj = ds["X"], ds["y"], ds["subjects"]
        has_bad = not np.isfinite(X).all()
        n_left = int(np.sum(y == 0))
        n_right = int(np.sum(y == 1))
        med_std = float(np.median(np.std(X, axis=-1)))
        print(
            f"- {ds['name']:18s} | X={X.shape} | subjects={len(np.unique(subj)):3d} | "
            f"left/right={n_left}/{n_right} | median_std={med_std:.2f} uV | NaN/Inf={has_bad}"
        )

    ch_stroke = set(datasets[0]["ch_names"])
    ch_physio = set(datasets[1]["ch_names"])
    ch_bci = set(datasets[2]["ch_names"])
    common_sp = sorted(ch_stroke & ch_physio)
    common_all = sorted(ch_stroke & ch_physio & ch_bci)
    print(f"\nCommon channels (Stroke ∩ PhysioNet): {len(common_sp)} -> {common_sp}")
    print(f"Common channels (All 3 datasets):     {len(common_all)} -> {common_all}")


def main() -> None:
    raw_dir = Path("data/raw")
    out_dir = Path("data/processed")
    out_dir.mkdir(parents=True, exist_ok=True)

    results = [
        preprocess_stroke_liu2024(raw_dir, out_dir),
        preprocess_healthy_physionet(raw_dir, out_dir),
        preprocess_healthy_bci_iv_2a(raw_dir, out_dir),
    ]
    print_summary(results)


if __name__ == "__main__":
    main()