from pathlib import Path
import json
import pandas as pd
import numpy as np
from scipy.signal import savgol_filter   # [ADDED] Assignment 2 smoothing

ROOT = Path(__file__).resolve().parent.parent
INPUT_DIR = ROOT / "data" / "raw_keypoints"
OUTPUT_DIR = ROOT / "data" / "dataset"

SEQ_LENGTH = 30
STRIDE = 15
VAL_RATIO = 0.2
SEED = 42

# =====================================================================
# [ADDED] Options (each one can be switched off for the comparison experiments)
# =====================================================================
REFINE = True            # Assignment 2 post-processing (swap fix, outliers, smoothing, bone lengths)
MAX_GAP = 10             # missing frames <= MAX_GAP are interpolated, longer gaps split the video
AUGMENT = True           # training data only (validation / test are never augmented)
AUG_MIRROR = True        # left-right mirror
AUG_SPEEDS = ()          # time-stretch factors, e.g. (0.8, 1.25). Off: not in the plan
AUG_NOISE_STD = 0.005    # Gaussian noise in meters (5 mm), 0 = off
IDLE_RULE = False        # (tried, not used for training) drop "standing still" windows (label from a motion rule, Week 12)
IDLE_SPEED = 0.15        # m/s, mean joint speed below this = not moving
IDLE_RAISED = 0.5        # and a wrist is near/above the shoulders in less than half the frames
VELOCITY = False         # (tried, not used: worse than E3) add joint velocities as input features (99 → 198 per frame)
FPS = 30                 # keypoints were resampled to 30 fps in p1



def output_dir_for(refine, augment, idle_rule=IDLE_RULE, velocity=VELOCITY):
    """Folder name follows the options, so different settings never overwrite each other."""
    name = ("dataset" + ("" if refine else "_norefine") + ("" if augment else "_noaug")
            + ("_noidle" if idle_rule else "") + ("_vel" if velocity else ""))
    return ROOT / "data" / name


def load_raw_keypoints(path):
    if path.suffix == ".npy":
        # Processed keypoints: (T, 33, 3)
        motion = np.load(path)

        if motion.ndim == 3 and motion.shape[1:] == (33, 3):
            return motion, np.ones(motion.shape[:2])

        raise ValueError(f"Invalid processed data shape: {motion.shape}")

    elif path.suffix == ".npz":
        # Raw keypoints: (T * 33, 6)
        data = np.load(path, allow_pickle=True)["data"].astype(float)

        df = pd.DataFrame(
            data,
            columns=["frame", "landmark", "x", "y", "z", "visibility"]
        )

        # [CHANGED] Keep the real time axis:
        # frames where MediaPipe found no person become NaN
        # (the original code silently glued the frames before and after together).
        f0, f1 = int(df.frame.min()), int(df.frame.max())
        motion = np.full((f1 - f0 + 1, 33, 3), np.nan)
        vis = np.zeros((f1 - f0 + 1, 33))

        t = df.frame.values.astype(int) - f0
        j = df.landmark.values.astype(int)
        motion[t, j] = df[["x", "y", "z"]].values
        vis[t, j] = df["visibility"].values

        return motion, vis


# =====================================================================
# [ADDED] Missing frames: interpolate short gaps, split at long gaps
# =====================================================================
def _interpolate_nan(seq):
    out = seq.copy()
    T = seq.shape[0]
    t = np.arange(T)
    flat = out.reshape(T, -1)
    for c in range(flat.shape[1]):
        col = flat[:, c]
        bad = np.isnan(col)
        if bad.any() and not bad.all():
            col[bad] = np.interp(t[bad], t[~bad], col[~bad])
    return out


# [ADDED] frames where MediaPipe lost the person: the skeleton "falls over"
# (torso lying sideways) for a moment. In these sports the torso never tilts
# more than ~45° (bowling lean), so > MAX_TILT° is a detection error.
# These frames become "missing" → short gaps interpolated, long gaps split.
MAX_TILT = 60


def remove_fallen_frames(motion, vis, max_tilt=MAX_TILT):
    shoulder = (motion[:, 11] + motion[:, 12]) / 2
    hip = (motion[:, 23] + motion[:, 24]) / 2
    up = shoulder - hip
    cos = up[:, 1] / (np.linalg.norm(up, axis=1) + 1e-8)          # y points up
    tilt = np.degrees(np.arccos(np.clip(cos, -1, 1)))
    fallen = tilt > max_tilt                                      # NaN frames stay missing
    motion, vis = motion.copy(), vis.copy()
    motion[fallen] = np.nan
    vis[fallen] = 0
    return motion, vis, int(fallen.sum())


def split_at_gaps(motion, vis, max_gap=MAX_GAP):
    """
    Returns a list of (motion, vis) segments.
    Gaps longer than max_gap frames cannot be interpolated reliably,
    so the video is cut there instead of inventing a long motion.
    """
    detected = ~np.isnan(motion[:, 0, 0])
    idx = np.flatnonzero(detected)
    if len(idx) == 0:
        return []

    segments = []
    start = idx[0]
    for a, b in zip(idx[:-1], idx[1:]):
        if b - a - 1 > max_gap:          # number of missing frames between a and b
            segments.append((start, a + 1))
            start = b
    segments.append((start, idx[-1] + 1))

    return [(_interpolate_nan(motion[s:e]), vis[s:e]) for s, e in segments]


# =====================================================================
# [ADDED] Assignment 2 post-processing (same functions as p1_2)
# =====================================================================
PARENT = {
    11: 23, 13: 11, 15: 13, 17: 15, 19: 15, 21: 15,     # left arm
    12: 24, 14: 12, 16: 14, 18: 16, 20: 16, 22: 16,     # right arm
    25: 23, 27: 25, 29: 27, 31: 27,                      # left leg
    26: 24, 28: 26, 30: 28, 32: 28,                      # right leg
}
FACE = list(range(0, 11))
SWAP_GROUPS = {
    "arms": [(13, 14), (15, 16), (17, 18), (19, 20), (21, 22)],
    "legs": [(25, 26), (27, 28), (29, 30), (31, 32)],
}


def fix_left_right_swaps(pts, ratio=0.5):
    out = pts.copy()
    for pairs in SWAP_GROUPS.values():
        L = [a for a, b in pairs]
        R = [b for a, b in pairs]
        for t in range(1, len(out)):
            prev = out[t - 1]
            keep = (np.linalg.norm(out[t, L] - prev[L], axis=1).sum()
                    + np.linalg.norm(out[t, R] - prev[R], axis=1).sum())
            swap = (np.linalg.norm(out[t, R] - prev[L], axis=1).sum()
                    + np.linalg.norm(out[t, L] - prev[R], axis=1).sum())
            if swap < ratio * keep:
                out[t, L + R] = out[t, R + L]
    return out


def remove_outliers(pts, vis, vis_thresh=0.3, k=6.0):
    """Single-frame spikes and low-visibility joints are re-interpolated."""
    speed = np.linalg.norm(np.diff(pts, axis=0), axis=2)
    med = np.median(speed, axis=0)
    mad = np.median(np.abs(speed - med), axis=0) * 1.4826 + 1e-6
    fast = speed > (med + k * mad)

    spike = np.zeros(pts.shape[:2], dtype=bool)
    spike[1:-1] = fast[:-1] & fast[1:]
    low_vis = (vis < vis_thresh) & (vis > 0)

    cleaned = pts.copy()
    cleaned[spike | low_vis] = np.nan
    cleaned = _interpolate_nan(cleaned)
    # a joint that was bad in every frame keeps its original values
    return np.where(np.isnan(cleaned), pts, cleaned)


def _savgol(x, window, polyorder):
    T = x.shape[0]
    if T < 5:
        return x.copy()
    window = min(window, T if T % 2 == 1 else T - 1)
    polyorder = min(polyorder, window - 1)
    return savgol_filter(x, window_length=window, polyorder=polyorder, axis=0)


def smooth_motion(pts, window=7, polyorder=2, z_window=11):
    # Assignment 2 used 9 / 15. Slightly shorter here so fast kicks and
    # swings (peak wrist/foot speed) are not blunted.
    out = pts.copy()
    out[..., :2] = _savgol(pts[..., :2], window, polyorder)
    out[..., 2] = _savgol(pts[..., 2], z_window, polyorder)
    return out


def enforce_bone_lengths(pts):
    out = pts.copy()
    lengths = {c: np.median(np.linalg.norm(pts[:, c] - pts[:, p], axis=1))
               for c, p in PARENT.items()}
    lengths = {c: (lengths[c] + lengths[c + 1 if c % 2 else c - 1]) / 2
               for c in lengths}
    for c, p in PARENT.items():
        d = pts[:, c] - pts[:, p]
        n = np.linalg.norm(d, axis=1, keepdims=True) + 1e-8
        out[:, c] = out[:, p] + d / n * lengths[c]
    shift = (out[:, [11, 12]] - pts[:, [11, 12]]).mean(axis=1, keepdims=True)
    out[:, FACE] += shift
    return out


def refine_motion(motion, vis):
    x = fix_left_right_swaps(motion)
    x = remove_outliers(x, vis)
    x = smooth_motion(x)
    x = enforce_bone_lengths(x)
    return x


# =====================================================================
# [ADDED] Augmentation (training data only)
# =====================================================================
# MediaPipe left/right pairs: eyes, ears, mouth, shoulders ... feet
MIRROR_PAIRS = [(1, 4), (2, 5), (3, 6), (7, 8), (9, 10)] + \
               [(a, a + 1) for a in range(11, 33, 2)]
MIRROR_INDEX = np.arange(33)
for a, b in MIRROR_PAIRS:
    MIRROR_INDEX[a], MIRROR_INDEX[b] = b, a


def mirror(motion):
    """Flip x and swap left/right joints (a right-handed swing becomes left-handed)."""
    out = motion[:, MIRROR_INDEX].copy()
    out[..., 0] *= -1
    return out


def time_stretch(motion, factor):
    """factor > 1 → slower (more frames), factor < 1 → faster."""
    T = len(motion)
    new_T = max(2, int(round(T * factor)))
    src = np.linspace(0, T - 1, new_T)
    flat = motion.reshape(T, -1)
    out = np.stack([np.interp(src, np.arange(T), flat[:, c])
                    for c in range(flat.shape[1])], axis=1)
    return out.reshape(new_T, 33, 3)


def augment(motion, rng, noise_std=AUG_NOISE_STD):
    """
    Returns (version, clean) pairs for one segment (original included).
    clean = the same version without noise (used by the idle rule,
    because noise itself would look like movement).
    """
    bases = [motion] + ([mirror(motion)] if AUG_MIRROR else [])
    versions = []
    for m in bases:
        versions.append(m)
        for f in AUG_SPEEDS:
            versions.append(time_stretch(m, f))
    pairs = [(v, v) for v in versions]
    if noise_std > 0:
        pairs += [(v + rng.normal(0, noise_std, v.shape), v) for v in versions]
    return pairs


# =====================================================================
# [ADDED] label from a motion rule (Week 12: "labels can be generated
# directly from motion data using motion features or predefined rules")
# A 1-second window where the person barely moves and keeps the arms down
# is "idle" (standing before/after the action), not the action itself.
# Archery holds are NOT idle: the arms are raised while drawing the bow.
# Removing these windows from TRAINING did not help (tried), so the rule is
# used only at PREDICTION time in p4 (idle seconds are shown as "idle").
# =====================================================================
def is_idle(window):
    """window: (SEQ_LENGTH, 99) → True if this second is just standing still."""
    w = window.reshape(-1, 33, 3)
    hip = (w[:, 23] + w[:, 24]) / 2
    rel = w - hip[:, None]                                    # ignore walking / camera shift
    speed = np.linalg.norm(np.diff(rel, axis=0), axis=2).mean() * 30   # m/s (30 fps)
    shoulder_y = (w[:, 11, 1] + w[:, 12, 1]) / 2              # y points up
    wrist_y = np.maximum(w[:, 15, 1], w[:, 16, 1])
    raised = (wrist_y > shoulder_y - 0.05).mean()             # share of frames with a raised arm
    return bool(speed < IDLE_SPEED and raised < IDLE_RAISED)


# =====================================================================
# [ADDED] (tried, not used) custom input feature (the TODO in this file:
# "Design custom input features from motion data (e.g. ... velocities)")
# Position says WHERE each joint is; velocity says HOW FAST and in which
# direction it moves (hand going up = shot, hand swinging down = bowling,
# foot suddenly very fast = kick).
# =====================================================================
def add_velocity(window):
    """(SEQ_LENGTH, 99) positions → (SEQ_LENGTH, 198) positions + velocities (m/s)."""
    vel = np.diff(window, axis=0, prepend=window[:1]) * FPS    # first frame: 0
    return np.concatenate([window, vel], axis=1)


def create_sequences(motion):
    """
    motion: (T, 33, 3)
    return: (N, SEQ_LENGTH, 99)
    """
    if motion.ndim != 3 or motion.shape[1:] != (33, 3):
        raise ValueError(f"Invalid motion shape: {motion.shape}")

    if not np.isfinite(motion).all():
        raise ValueError("Motion contains NaN or Inf")

    sequences = []

    for start in range(0, len(motion) - SEQ_LENGTH + 1, STRIDE):
        clip = motion[start:start + SEQ_LENGTH]
        sequences.append(clip.reshape(SEQ_LENGTH, 99))

    return sequences


def split_video_paths(paths, rng):
    """
    Split by video, not by individual sequence.
    """
    paths = list(paths)
    rng.shuffle(paths)

    if len(paths) < 2:
        raise ValueError(
            "Each class needs at least two videos "
            "for train/validation splitting."
        )

    n_val = max(1, round(len(paths) * VAL_RATIO))
    n_val = min(n_val, len(paths) - 1)

    return paths[n_val:], paths[:n_val]


# [ADDED] same steps for any video (also used later for the test videos)
def process_video(path, refine=REFINE):
    """Load → split at long gaps → refine. Returns a list of (T,33,3) segments + log."""
    motion, vis = load_raw_keypoints(path)
    log = {"frames": int(len(motion)),
           "missing": int(np.isnan(motion[:, 0, 0]).sum())}
    if refine:   # [ADDED] fallen skeleton = detection error → treated like a missing frame
        motion, vis, log["fallen"] = remove_fallen_frames(motion, vis)
    segments = []
    for seg, seg_vis in split_at_gaps(motion, vis):
        if len(seg) < SEQ_LENGTH:
            continue                               # too short for one window
        segments.append(refine_motion(seg, seg_vis) if refine else seg)
    log["segments"] = len(segments)
    return segments, log


def build_dataset(refine=REFINE, use_aug=AUGMENT, idle_rule=IDLE_RULE, velocity=VELOCITY):
    noise_std = AUG_NOISE_STD
    out_dir = output_dir_for(refine, use_aug, idle_rule, velocity)   # [ADDED]
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    # [ADDED] separate random generator for augmentation, so the train/val split
    # is identical in every experiment (AUGMENT on/off, REFINE on/off)
    aug_rng = np.random.default_rng(SEED + 1)

    class_dirs = sorted(
        p for p in INPUT_DIR.iterdir() if p.is_dir()
    )

    if not class_dirs:
        raise RuntimeError(f"No class folders found: {INPUT_DIR}")

    labels = {
        class_dir.name: i
        for i, class_dir in enumerate(class_dirs)
    }

    X_train, y_train = [], []
    X_val, y_val = [], []
    info = {"options": {"REFINE": refine, "MAX_GAP": MAX_GAP, "AUGMENT": use_aug,
                        "AUG_MIRROR": AUG_MIRROR, "AUG_SPEEDS": list(AUG_SPEEDS),
                        "AUG_NOISE_STD": noise_std, "IDLE_RULE": idle_rule, "VELOCITY": velocity,
                        "SEQ_LENGTH": SEQ_LENGTH, "STRIDE": STRIDE, "SEED": SEED},
            "videos": []}   # [ADDED] per-video log for the report

    for class_dir in class_dirs:
        label = labels[class_dir.name]
        # paths = sorted(class_dir.glob("*.npy"))
        paths = sorted(list(class_dir.glob("*.npz")) +
    list(class_dir.glob("*.npy")))

        train_paths, val_paths = split_video_paths(paths, rng)

        print(f"\nClass: {class_dir.name}")
        print(f"  Train videos: {len(train_paths)}")
        print(f"  Val videos:   {len(val_paths)}")

        for split, selected_paths in [
            ("train", train_paths),
            ("val", val_paths),
        ]:
            for path in selected_paths:
                # [CHANGED] load + gap split + Assignment 2 post-processing
                segments, log = process_video(path, refine)

                sequences = []
                n_original = 0
                n_idle = 0
                for seg in segments:
                    n_original += len(create_sequences(seg))
                    if idle_rule:
                        n_idle += int(sum(bool(is_idle(w)) for w in create_sequences(seg)))
                    # [ADDED] augmentation only for training videos
                    pairs = augment(seg, aug_rng, noise_std) if (use_aug and split == "train") else [(seg, seg)]
                    for v, clean in pairs:
                        wins = create_sequences(v)
                        if idle_rule:   # [ADDED] optional: drop idle seconds (decided on the clean version)
                            keep = [not is_idle(c) for c in create_sequences(clean)]
                            wins = [w for w, k in zip(wins, keep) if k]
                        if velocity:    # [ADDED] (tried, not used)
                            wins = [add_velocity(w) for w in wins]
                        sequences.extend(wins)

                log.update({"class": class_dir.name, "file": path.name, "split": split,
                            "windows": n_original, "idle_removed": n_idle,
                            "windows_after_aug": len(sequences)})
                info["videos"].append(log)
                print(f"    [{split}] {path.name}: {log['frames']} frames, "
                      f"missing {log['missing']}"
                      + (f" (+{log['fallen']} fallen)" if log.get("fallen") else "")
                      + f", segments {log['segments']}, "
                      f"windows {n_original}"
                      + (f" - idle {n_idle}" if idle_rule else "")
                      + f" → {len(sequences)}")

                if not sequences:
                    print(f"  Skipped (too short): {path.name}")
                    continue

                if split == "train":
                    X_train.extend(sequences)
                    y_train.extend([label] * len(sequences))
                else:
                    X_val.extend(sequences)
                    y_val.extend([label] * len(sequences))

    if not X_train or not X_val:
        raise RuntimeError(
            "No valid training or validation sequences were created."
        )

    X_train = np.asarray(X_train, dtype=np.float32)
    X_val = np.asarray(X_val, dtype=np.float32)
    y_train = np.asarray(y_train, dtype=np.int64)
    y_val = np.asarray(y_val, dtype=np.int64)

    np.save(out_dir / "X_train.npy", X_train)
    np.save(out_dir / "y_train.npy", y_train)
    np.save(out_dir / "X_val.npy", X_val)
    np.save(out_dir / "y_val.npy", y_val)

    with open(out_dir / "labels.json", "w", encoding="utf-8") as f:
        json.dump(labels, f, indent=2, ensure_ascii=False)

    # [ADDED] dataset log (which video went where, how many windows)
    info["counts"] = {
        name: {"train": int((y_train == i).sum()), "val": int((y_val == i).sum())}
        for name, i in labels.items()
    }
    with open(out_dir / "dataset_info.json", "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2, ensure_ascii=False)

    print("\nDataset created successfully!")
    print("Output: ", out_dir)
    print("X_train:", X_train.shape)
    print("y_train:", y_train.shape)
    print("X_val:  ", X_val.shape)
    print("y_val:  ", y_val.shape)
    print("Labels: ", labels)
    print("Per class (train / val windows):")
    for name, c in info["counts"].items():
        print(f"  {name:16s} {c['train']:5d} / {c['val']:4d}")


if __name__ == "__main__":
    import sys
    # [CHANGED] ▶ (no arguments) builds every dataset the experiments use.
    # "python p2_create_dataset.py --one" builds only data/dataset (current options).
    if "--one" not in sys.argv:
        # [ADDED] build the three datasets used in the experiments at once
        #   dataset_norefine_noaug (E0) / dataset_noaug (E1) / dataset (E2, E3)
        for refine, use_aug, idle, vel in [(False, False, False, False),
                                           (True, False, False, False),
                                           (True, True, False, False)]:
            print("\n" + "=" * 60)
            print(f"REFINE={refine}  AUGMENT={use_aug}  IDLE_RULE={idle}  VELOCITY={vel}")
            print("=" * 60)
            build_dataset(refine, use_aug, idle, vel)
    else:
        build_dataset()
