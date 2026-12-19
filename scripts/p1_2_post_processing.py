"""
[CHANGED for the final project] Post-processing check
Run order: p1 → p1_2 → p2 → p3 → p4

The post-processing itself (Assignment 2 steps + fallen-frame removal) lives in
p2_create_dataset.py, so the dataset always uses exactly the same code.
This script lets you SEE what it does:

  1) table per video: frames, missing frames, fallen frames, frames used
  2) data/processed/<class>/<video>.npy  post-processed keypoints (T, 33, 3)
     data/processed/<class>/<video>.csv  Unity CSV (Assignment 2 format, feet on the ground)
  3) results/keypoint_check.png          skeleton snapshots of every video
     (results/keypoint_check_test.png    the same for test videos, if any)
  4) 3D web viewer (provided utils/viser_test.py): pick a video, switch
     raw ↔ post-processed. Open the address viser prints (usually http://localhost:8080),
     stop with Ctrl + C.                  VISUALIZE = False to skip

Run: ▶ in VS Code, or  python scripts/p1_2_post_processing.py
"""
from pathlib import Path
import re
import sys
import time

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from p2_create_dataset import (load_raw_keypoints, remove_fallen_frames,
                               split_at_gaps, refine_motion, SEQ_LENGTH)

VISUALIZE = True          # open the web viewer at the end
FPS = 30
OUT_DIR = ROOT / "data" / "processed"
RESULT_DIR = ROOT / "results"


# =====================================================================
# 1-2) post-process every video, save .npy + Unity CSV
# =====================================================================
FOOT_JOINTS = [27, 28, 29, 30, 31, 32]    # ankles, heels, toes


def ground_correction(motion):
    """Assignment 2: lowest foot point of every frame on y = 0 (no floating / sinking in Unity)."""
    seq = motion.copy()
    seq[:, :, 1] -= seq[:, FOOT_JOINTS, 1].min(axis=1)[:, None]
    return seq


def export_unity_csv(motion, output_path):
    """(T, 33, 3) → Unity CSV (frame, landmark, x, y, z, visibility). Same as Assignment 2."""
    motion = ground_correction(motion)        # Unity only; the model uses hip-centred data
    T = len(motion)
    xyz = motion.reshape(-1, 3)
    df = pd.DataFrame({"frame": np.repeat(np.arange(T), 33), "landmark": np.tile(np.arange(33), T),
                       "x": xyz[:, 0], "y": xyz[:, 1], "z": xyz[:, 2], "visibility": 1.0})
    df.to_csv(output_path, index=False, encoding="utf-8")


def post_process(motion, vis):
    """Same steps as p2: fallen frames out → split at long gaps → Assignment 2 refinement.
    Pieces shorter than one window (1 s) are dropped, as in p2."""
    motion, vis, n_fallen = remove_fallen_frames(motion, vis)
    pieces = [refine_motion(s, v) for s, v in split_at_gaps(motion, vis) if len(s) >= SEQ_LENGTH]
    used = np.concatenate(pieces) if pieces else np.zeros((0, 33, 3))
    return used, n_fallen, len(pieces)


def process_all():
    paths = sorted((ROOT / "data" / "raw_keypoints").glob("*/*.npz"))
    if not paths:
        print("No keypoint files in data/raw_keypoints/<class>/ (run p1 first)")
        return False

    print(f"{'class':16s} {'video':8s} {'frames':>6s} {'missing':>7s} {'fallen':>6s} "
          f"{'pieces':>6s} {'used':>11s}")
    for path in paths:
        motion, vis = load_raw_keypoints(path)
        n_frames, n_missing = len(motion), int(np.isnan(motion[:, 0, 0]).sum())
        used, n_fallen, n_pieces = post_process(motion, vis)
        out = OUT_DIR / path.parent.name
        out.mkdir(parents=True, exist_ok=True)
        np.save(out / f"{path.stem}.npy", used)
        if len(used):
            export_unity_csv(used, out / f"{path.stem}.csv")
        warn = "  ← check" if len(used) < 0.7 * n_frames else ""
        print(f"{path.parent.name:16s} {path.stem:8s} {n_frames:6d} {n_missing:7d} {n_fallen:6d} "
              f"{n_pieces:6d} {len(used):5d} ({len(used) / n_frames:.0%}){warn}")
    print(f"\nSaved post-processed keypoints + Unity CSV → {OUT_DIR}")
    return True


# =====================================================================
# 3) skeleton snapshots of every video (results/keypoint_check.png)
#    1/4, 1/2, 3/4 of each clip (light → dark), front view (x, y)
# =====================================================================
# row order and Korean names (used when a Korean font is available)
CLASSES = ["baseball_swing", "basketball_shot", "soccer_kick", "bowling", "archery"]
KOREAN = {"baseball_swing": "야구 스윙", "basketball_shot": "농구 슛",
          "soccer_kick": "축구 킥", "bowling": "볼링 투구", "archery": "양궁"}

# skeleton lines (BlazePose indices)
BONES = [(11, 12), (23, 24), (11, 23), (12, 24),            # torso
         (11, 13), (13, 15), (12, 14), (14, 16),            # arms
         (23, 25), (25, 27), (24, 26), (26, 28),            # legs
         (27, 31), (28, 32), (0, 11), (0, 12)]              # feet, head
SHADES = ["#9bb7d4", "#4a7fb5", "#1f3a5f"]                  # 1/4, 1/2, 3/4


def use_korean_font():
    """Malgun Gothic (Windows) / AppleGothic (Mac) / Noto Sans CJK (Linux) if installed."""
    for name in ["Malgun Gothic", "AppleGothic", "Noto Sans CJK KR", "NanumGothic"]:
        if any(f.name == name for f in font_manager.fontManager.ttflist):
            plt.rcParams["font.family"] = name
            plt.rcParams["axes.unicode_minus"] = False
            return True
    return False


def load_frames(path):
    """npz from p1 → dict {frame: (33, 3)} of detected frames only."""
    data = np.load(path, allow_pickle=True)["data"].astype(float)
    frames = {}
    for f in np.unique(data[:, 0]).astype(int):
        rows = data[data[:, 0] == f]
        pts = np.full((33, 3), np.nan)
        pts[rows[:, 1].astype(int)] = rows[:, 2:5]
        frames[f] = pts
    return frames


def video_number(path):
    m = re.search(r"(\d+)", path.stem)
    return int(m.group(1)) if m else 0


def draw_keypoint_check(split="train"):
    """split: "train" (data/raw_keypoints) or "test" (data/test_keypoints). Returns the image path."""
    in_dir = ROOT / "data" / ("test_keypoints" if split == "test" else "raw_keypoints")
    out_path = RESULT_DIR / ("keypoint_check_test.png" if split == "test" else "keypoint_check.png")

    korean = use_korean_font()
    classes = [c for c in CLASSES if (in_dir / c).is_dir()]
    files = {c: sorted((in_dir / c).glob("*.npz"), key=video_number) for c in classes}
    files = {c: v for c, v in files.items() if v}
    classes = [c for c in classes if c in files]
    if not classes:
        print(f"No keypoint files in {in_dir}")
        return None
    n_cols = max(len(v) for v in files.values())

    fig, axes = plt.subplots(len(classes), n_cols,
                             figsize=(2.2 * n_cols, 2.6 * len(classes)), squeeze=False)
    for r, c in enumerate(classes):
        for k in range(n_cols):
            ax = axes[r][k]
            ax.axis("off")
            if k >= len(files[c]):
                continue
            path = files[c][k]
            frames = load_frames(path)
            keys = sorted(frames)
            for q, color in zip([0.25, 0.5, 0.75], SHADES):
                pts = frames[keys[int(q * (len(keys) - 1))]]
                for a, b in BONES:
                    ax.plot([pts[a, 0], pts[b, 0]], [pts[a, 1], pts[b, 1]],
                            color=color, lw=1.6, solid_capstyle="round")
            name = KOREAN[c] if korean else c
            ax.set_title(f"{name} {video_number(path)}", fontsize=10, fontweight="bold")
            ax.set_aspect("equal")
            ax.set_xlim(-1.0, 1.0)
            ax.set_ylim(-1.1, 1.0)

    title = ("추출된 관절 확인 (각 영상의 1/4·1/2·3/4 지점, 정면 투영)" if korean
             else "Extracted keypoints (1/4, 1/2, 3/4 of each video, front view)")
    if split == "test":
        title = title.replace("추출된 관절 확인", "테스트 영상 관절 확인").replace(
            "Extracted keypoints", "Test keypoints")
    fig.suptitle(title, fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=130)
    plt.close()
    print("Saved:", out_path)
    return out_path



# =====================================================================
# 4) 3D web viewer
# =====================================================================
def find_videos():
    """{menu label: npz path} for training and test keypoints."""
    videos = {}
    for folder in ["raw_keypoints", "test_keypoints"]:
        for path in sorted((ROOT / "data" / folder).glob("*/*.npz")):
            cls = path.parent.name
            videos[f"{KOREAN.get(cls, cls)} / {path.stem}"] = path
    return videos


def load_for_view(path, refined):
    """
    (T, 33, 3) ready to draw.
    raw     : only frames where a person was detected (gaps skipped)
    refined : p2 pipeline (fallen frames removed → gap split → swap fix, outliers,
              smoothing, bone lengths)
    Feet are put on the grid (y = 0) using the lowest foot point of the clip.
    """
    motion, vis = load_raw_keypoints(path)
    if refined:
        seq, _, _ = post_process(motion, vis)
    else:
        seq = motion[~np.isnan(motion[:, 0, 0])]
    seq = seq.copy()
    seq[:, :, 1] -= np.nanmin(seq[:, [27, 28, 29, 30, 31, 32], 1])
    return seq


def view_keypoints():
    videos = find_videos()
    if not videos:
        print("No keypoint files in data/raw_keypoints or data/test_keypoints (run p1 first)")
        return

    from utils.viser_test import PoseViser   # provided viewer (Assignment 2)
    vis = PoseViser(fps=FPS)
    gui = vis.server.gui

    video_menu = gui.add_dropdown("Video", options=list(videos), initial_value=list(videos)[0])
    refined_box = gui.add_checkbox("Post-processing (p2)", initial_value=True)
    playing_box = gui.add_checkbox("Play", initial_value=True)
    frame_slider = gui.add_slider("Frame", min=0, max=1, step=1, initial_value=0)
    info = gui.add_markdown("")

    state = {"seq": None}

    def reload(_=None):
        path = videos[video_menu.value]
        seq = load_for_view(path, refined_box.value)
        state["seq"] = seq
        frame_slider.max = max(1, len(seq) - 1)
        frame_slider.value = 0
        data = np.load(path, allow_pickle=True)
        ratio = float(data["detected_ratio"]) if "detected_ratio" in data.files else float("nan")
        info.content = (f"**{video_menu.value}**  \n"
                        f"{len(seq)} frames ({len(seq) / FPS:.1f} s), "
                        f"person detected in {ratio:.0%} of frames  \n"
                        f"`{path.relative_to(ROOT)}`")
        print(f"▶ {video_menu.value}  ({len(seq)} frames)")

    video_menu.on_update(reload)
    refined_box.on_update(reload)
    reload()

    print("Stop with Ctrl + C")
    try:
        while True:
            seq = state["seq"]
            t = int(frame_slider.value)
            vis._update_frame(seq[min(t, len(seq) - 1)])
            if playing_box.value:
                frame_slider.value = (t + 1) % len(seq)
            time.sleep(1 / FPS)
    except KeyboardInterrupt:
        print("🛑 Stopped.")



def main():
    if not process_all():
        return
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    draw_keypoint_check("train")
    draw_keypoint_check("test")
    if VISUALIZE:
        view_keypoints()


if __name__ == "__main__":
    main()
