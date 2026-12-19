"""
[CHANGED for the final project] Test evaluation + demo
Run order: p1 → p1_2 → p2 → p3 → p4      (▶ in VS Code)

1) TEST SCORE  every video in data/test_keypoints/<class>/ (never used in training)
   - the same post-processing as p2 (fallen frames out, gaps, Assignment 2 steps)
   - 1-second windows (30 frames, stride 15) → prediction per window
   - "idle" rule (Week 12: label from a motion rule): a second where the person
     barely moves with the arms down is shown as idle and not scored
   - every model in TEST_MODELS, every seed → window accuracy mean ± std,
     video accuracy (window probabilities averaged, as in the provided p4)
   → results/test/test_results.csv, per_window_<model>.csv, confusion_matrix_<model>.png

2) DEMO VIDEO  the test videos with the prediction of FINAL_MODEL written on top
   (green = correct, red = wrong, gray = idle) + probability bars
   → results/demo/demo_all.mp4 (all test videos one after another)

3) UNITY CSV  post-processed test keypoints, feet on the ground
   → data/output/<class>_<video>_<prediction>.csv

4) VISUALIZE = True → 3D viewer (provided PoseViser) of one test video with its prediction
"""
from pathlib import Path
import sys
import json

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import p2_create_dataset as p2                 # same post-processing as training
from p3_train_mlp import build_model, EXPERIMENTS, SEEDS

TEST_MODELS = ["E2", "E3"]   # models scored on the test videos
FINAL_MODEL = "E3"           # model used for the demo video / Unity / viewer
DEMO_SEED = 42               # checkpoint shown in the demo
MAKE_DEMO = True
VISUALIZE = False            # True: open the 3D viewer at the end (stop with Ctrl + C)
VIEW_VIDEO = "basketball_shot/테스트_3.npz"

TEST_DIR = ROOT / "data" / "test_keypoints"
VIDEO_LIST_CSV = ROOT / "data" / "video_list.csv"
OUT_DIR = ROOT / "results" / "test"
DEMO_DIR = ROOT / "results" / "demo"
UNITY_DIR = ROOT / "data" / "output"
LABEL_PATH = ROOT / "data" / "dataset" / "labels.json"

SEQ_LENGTH = p2.SEQ_LENGTH
STRIDE = p2.STRIDE
FPS = 30
KOREAN = {"baseball_swing": "야구 스윙", "basketball_shot": "농구 슛",
          "soccer_kick": "축구 킥", "bowling": "볼링 투구", "archery": "양궁"}


# =====================================================================
# Keypoints → windows (with the frame where each window starts)
# =====================================================================
def split_with_offsets(motion, vis, max_gap=p2.MAX_GAP):
    """Same as p2.split_at_gaps, but also returns where each piece starts."""
    idx = np.flatnonzero(~np.isnan(motion[:, 0, 0]))
    if len(idx) == 0:
        return []
    bounds, start = [], idx[0]
    for a, b in zip(idx[:-1], idx[1:]):
        if b - a - 1 > max_gap:
            bounds.append((start, a + 1))
            start = b
    bounds.append((start, idx[-1] + 1))
    return [(s, p2._interpolate_nan(motion[s:e]), vis[s:e]) for s, e in bounds]


def video_windows(path):
    """→ windows (N, 30, 99), start frames (N,), idle flags (N,), refined motion for Unity."""
    motion, vis = p2.load_raw_keypoints(path)
    motion, vis, _ = p2.remove_fallen_frames(motion, vis)
    wins, starts, pieces = [], [], []
    for offset, seg, seg_vis in split_with_offsets(motion, vis):
        if len(seg) < SEQ_LENGTH:
            continue
        seg = p2.refine_motion(seg, seg_vis)
        pieces.append(seg)
        for s in range(0, len(seg) - SEQ_LENGTH + 1, STRIDE):
            wins.append(seg[s:s + SEQ_LENGTH].reshape(SEQ_LENGTH, 99))
            starts.append(offset + s)
    if not wins:
        return None
    wins = np.asarray(wins, dtype=np.float32)
    idle = np.array([p2.is_idle(w) for w in wins])
    return wins, np.asarray(starts), idle, np.concatenate(pieces)


def load_models(name, n_classes, device):
    models = {}
    for seed in SEEDS:
        ckpt = ROOT / "checkpoints" / f"{name}_{EXPERIMENTS[name]['model']}_seed{seed}.pth"
        if ckpt.exists():
            m = build_model(EXPERIMENTS[name]["model"], n_classes).to(device)
            m.load_state_dict(torch.load(ckpt, map_location=device))
            m.eval()
            models[seed] = m
    return models


def predict(model, wins, device):
    with torch.no_grad():
        return torch.softmax(model(torch.from_numpy(wins).to(device)), dim=1).cpu().numpy()


# =====================================================================
# 1) Test score
# =====================================================================
def evaluate(videos, class_names, device):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows, demo_probs = [], {}
    for name in TEST_MODELS:
        models = load_models(name, len(class_names), device)
        if not models:
            print(f"[{name}] no checkpoints → skipped (run p3 first)")
            continue
        per_window, win_acc, vid_acc = [], [], []
        y_true_all, y_pred_all = [], []
        for seed, model in models.items():
            ok_w = n_w = ok_v = 0
            for v in videos:
                probs = predict(model, v["wins"], device)
                pred = probs.argmax(1)
                use = ~v["idle"]
                ok_w += int((pred[use] == v["label"]).sum())
                n_w += int(use.sum())
                video_pred = probs[use].mean(0).argmax() if use.any() else probs.mean(0).argmax()
                ok_v += int(video_pred == v["label"])
                y_true_all += [v["label"]] * int(use.sum())
                y_pred_all += pred[use].tolist()
                if name == FINAL_MODEL and seed == DEMO_SEED:
                    demo_probs[v["key"]] = probs
                for k in range(len(pred)):
                    per_window.append({"model": name, "seed": seed, "class": v["cls"], "video": v["file"],
                                       "start_frame": int(v["starts"][k]),
                                       "time_s": round(v["starts"][k] / FPS, 2),
                                       "true": v["cls"],
                                       "pred": "idle" if v["idle"][k] else class_names[pred[k]],
                                       "confidence": round(float(probs[k].max()), 3),
                                       "correct": "" if v["idle"][k] else bool(pred[k] == v["label"])})
            win_acc.append(ok_w / max(n_w, 1))
            vid_acc.append(ok_v / len(videos))

        pd.DataFrame(per_window).to_csv(OUT_DIR / f"per_window_{name}.csv", index=False, encoding="utf-8-sig")
        per_class = {}
        yt, yp = np.array(y_true_all), np.array(y_pred_all)
        for i, c in enumerate(class_names):
            per_class[c] = round(float((yp[yt == i] == i).mean()), 2) if (yt == i).any() else None
        rows.append({"model": name, "type": EXPERIMENTS[name]["model"], "seeds": len(models),
                     "test_windows": n_w, "window_acc_mean": round(float(np.mean(win_acc)), 3),
                     "window_acc_std": round(float(np.std(win_acc)), 3),
                     "video_acc_mean": round(float(np.mean(vid_acc)), 3), **per_class})
        save_confusion(name, yt, yp, class_names)

    # [ADDED] per test video (e.g. same action filmed from two angles)
    if rows:
        pw = pd.concat([pd.read_csv(OUT_DIR / f"per_window_{n}.csv") for n in TEST_MODELS
                        if (OUT_DIR / f"per_window_{n}.csv").exists()])
        pw = pw[pw["pred"] != "idle"]
        per_video = (pw.assign(correct=pw["correct"].astype(str) == "True")
                     .groupby(["class", "video", "model"])["correct"].mean().unstack("model").round(2))
        per_video.insert(0, "windows", (pw[pw["seed"] == SEEDS[0]].groupby(["class", "video"]).size()
                                        // len(TEST_MODELS)).astype(int))
        per_video.to_csv(OUT_DIR / "per_video.csv", encoding="utf-8-sig")
        save_per_video_figure(per_video)   # [ADDED] results/test/per_video.png
        print("\n=== per test video (window accuracy, seeds averaged) ===")
        print(per_video.to_string())

    if rows:
        df = pd.DataFrame(rows)
        df.to_csv(OUT_DIR / "test_results.csv", index=False, encoding="utf-8-sig")
        save_test_figure(rows, class_names)   # [ADDED] results/test/test_summary.png
        print("\n=== TEST (videos never used in training; idle seconds not scored) ===")
        print(df.to_string(index=False))
        print(f"\nSaved → {OUT_DIR}")
    return demo_probs


# [ADDED] one figure for the report: validation vs test, and test accuracy per class
def save_test_figure(rows, class_names):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    colors = {"E2": "#2a78d6", "E3": "#eb6834"}
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"width_ratios": [1, 2]})

    # left: validation (p3) vs test (p4), mean ± std over seeds
    x = np.arange(2)
    w = 0.38
    for i, r in enumerate(rows):
        name = r["model"]
        val_path = ROOT / "results" / name / "summary.json"
        val = json.loads(val_path.read_text(encoding="utf-8")) if val_path.exists() else None
        means = [val["val_acc_mean"] if val else np.nan, r["window_acc_mean"]]
        stds = [val["val_acc_std"] if val else 0, r["window_acc_std"]]
        bars = ax[0].bar(x + (i - 0.5) * w, means, w, yerr=stds, capsize=3,
                         color=colors.get(name, "gray"), label=f"{name} {r['type'].upper()}")
        for b_, m, s in zip(bars, means, stds):
            ax[0].text(b_.get_x() + b_.get_width() / 2, m + s + 0.02, f"{m:.2f}", ha="center", fontsize=9)
    ax[0].set_xticks(x, ["validation\n(1 YouTube video / class)", "test\n(2 YouTube + 1 self-filmed / class)"])
    ax[0].set_ylim(0, 1.1)
    ax[0].set_ylabel("window accuracy")
    ax[0].set_title("Validation vs test")
    ax[0].legend(fontsize=8, loc="lower left")

    # right: test accuracy per class
    x = np.arange(len(class_names))
    for i, r in enumerate(rows):
        vals = [r[c] if r[c] is not None else np.nan for c in class_names]
        bars = ax[1].bar(x + (i - 0.5) * w, vals, w, color=colors.get(r["model"], "gray"),
                         label=f"{r['model']} {r['type'].upper()}")
        for b_, v in zip(bars, vals):
            if not np.isnan(v):
                ax[1].text(b_.get_x() + b_.get_width() / 2, v + 0.02, f"{v:.2f}", ha="center", fontsize=8)
    ax[1].set_xticks(x, class_names, rotation=15)
    ax[1].set_ylim(0, 1.1)
    ax[1].set_title("Test accuracy per class")
    ax[1].legend(fontsize=8)
    for a_ in ax:
        a_.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "test_summary.png", dpi=150)
    plt.close()


# [ADDED] accuracy of every test video (YouTube 1, 2 and self-filmed 3), grouped by class
def save_per_video_figure(per_video):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    colors = {"E2": "#2a78d6", "E3": "#eb6834"}
    models = [m for m in TEST_MODELS if m in per_video.columns]
    df = per_video.reset_index()
    fig, ax = plt.subplots(figsize=(13, 4.4))
    x, labels, ticks, pos = 0.0, [], [], []
    w = 0.8 / max(len(models), 1)
    for cls, g in df.groupby("class", sort=False):
        start = x
        for _, r in g.iterrows():
            pos.append(x)
            self_filmed = r["video"].startswith("테스트_3")
            for i, m in enumerate(models):
                ax.bar(x + (i - (len(models) - 1) / 2) * w, r[m], w, color=colors.get(m, "gray"),
                       edgecolor="black" if self_filmed else "none", linewidth=1.2,
                       label=f"{m} {EXPERIMENTS[m]['model'].upper()}" if x == 0 else None)
            labels.append(("self" if self_filmed else "YT" + r["video"][4]) + f"\n({int(r['windows'])})")
            x += 1
        ticks.append(((start + x - 1) / 2, cls))
        x += 0.6
    ax.set_xticks(pos, labels, fontsize=8)
    for tx, cls in ticks:
        ax.text(tx, -0.27, cls, ha="center", fontsize=10, fontweight="bold", transform=ax.get_xaxis_transform())
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("window accuracy")
    ax.set_title("Test accuracy per video   (YT = YouTube, self = self-filmed, black edge;  (n) = 1-second windows)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "per_video.png", dpi=150, bbox_inches="tight")
    plt.close()


def save_confusion(name, y_true, y_pred, class_names):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
    except ImportError:
        return
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    ConfusionMatrixDisplay(cm, display_labels=class_names).plot(
        cmap="Blues", xticks_rotation=30, colorbar=False)
    plt.title(f"{name} TEST (seeds summed)")
    plt.tight_layout()
    plt.savefig(OUT_DIR / f"confusion_matrix_{name}.png", dpi=150)
    plt.close()


# =====================================================================
# 2) Demo video
# =====================================================================
def find_font(size):
    from PIL import ImageFont
    for p in ["C:/Windows/Fonts/malgunbd.ttf", "C:/Windows/Fonts/malgun.ttf",
              "/System/Library/Fonts/AppleSDGothicNeo.ttc",
              "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"]:
        if Path(p).exists():
            return ImageFont.truetype(p, size), True
    return ImageFont.load_default(), False


def youtube_id(url):
    import re
    m = re.search(r"(?:v=|youtu\.be/|shorts/)([A-Za-z0-9_-]{11})", url)
    return m.group(1) if m else None


def video_sources():
    """test npz key ('class/테스트_3.npz') → (video file, start s, speed) from video_list.csv.
    Self-filmed: the path in the list. YouTube: data/raw_videos/<video id>.mp4 (downloaded by p1)."""
    src = {}
    if not VIDEO_LIST_CSV.exists():
        return src
    df = pd.read_csv(VIDEO_LIST_CSV, encoding="utf-8-sig")
    folder = {"야구 스윙": "baseball_swing", "농구 슛": "basketball_shot", "축구 킥": "soccer_kick",
              "볼링 투구": "bowling", "양궁": "archery"}
    for _, r in df.iterrows():
        if not str(r["용도"]).startswith("테스트"):
            continue
        url = str(r["유튜브 주소"])
        vid = youtube_id(url)
        p = ROOT / "data" / "raw_videos" / f"{vid}.mp4" if vid else Path(url)
        p = p if p.is_absolute() else ROOT / p
        if p.exists() and r["클래스"] in folder:
            key = f"{folder[r['클래스']]}/{str(r['번호']).replace(' ', '_')}.npz"
            start = r.get("시작(초)")
            speed = r.get([c for c in df.columns if str(c).startswith("배속")][0]) \
                if any(str(c).startswith("배속") for c in df.columns) else 1
            src[key] = (p, float(start) if pd.notna(start) and str(start).strip() != "" else 0.0,
                        float(speed) if pd.notna(speed) and str(speed).strip() != "" else 1.0)
    return src


def window_at(frame, starts):
    """Index of the window whose centre is closest to this frame (None outside all windows)."""
    centres = starts + SEQ_LENGTH / 2
    k = int(np.argmin(np.abs(centres - frame)))
    return k if abs(centres[k] - frame) <= STRIDE else None


def make_demo(videos, demo_probs, class_names):
    import cv2
    from PIL import Image, ImageDraw
    sources = video_sources()
    if not sources:
        print("No test video files found in video_list.csv → demo skipped")
        return
    DEMO_DIR.mkdir(parents=True, exist_ok=True)
    font_big, korean = find_font(34)
    font_small, _ = find_font(22)
    font_tiny, _ = find_font(15)
    name = (lambda c: KOREAN.get(c, c)) if korean else (lambda c: c)

    W, H = 540, 960
    out_path = DEMO_DIR / "demo_all.mp4"
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    for v in videos:
        if v["key"] not in sources or v["key"] not in demo_probs:
            continue
        path, start_s, speed = sources[v["key"]]
        probs = demo_probs[v["key"]]
        cap = cv2.VideoCapture(str(path))
        if hasattr(cv2, "CAP_PROP_ORIENTATION_AUTO"):
            cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
        src_fps = cap.get(cv2.CAP_PROP_FPS) or FPS
        cap.set(cv2.CAP_PROP_POS_MSEC, start_s * 1000)
        t = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            kp_frame = int(round(t * FPS / src_fps / speed))   # keypoints: 30 fps of real time
            t += 1
            if kp_frame > v["starts"][-1] + SEQ_LENGTH:
                break
            h, w = frame.shape[:2]
            s = min(W / w, H / h)
            frame = cv2.resize(frame, (int(w * s), int(h * s)))
            canvas = np.zeros((H, W, 3), np.uint8)
            y0, x0 = (H - frame.shape[0]) // 2, (W - frame.shape[1]) // 2
            canvas[y0:y0 + frame.shape[0], x0:x0 + frame.shape[1]] = frame
            img = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
            d = ImageDraw.Draw(img, "RGBA")
            d.rectangle([0, 0, W, 190], fill=(0, 0, 0, 170))
            d.text((16, 10), f"정답: {name(v['cls'])}" if korean else f"True: {v['cls']}",
                   font=font_small, fill=(255, 255, 255))
            k = window_at(kp_frame, v["starts"])
            if k is None:
                d.text((16, 44), "—", font=font_big, fill=(200, 200, 200))
            elif v["idle"][k]:
                d.text((16, 44), "대기 (idle)" if korean else "idle", font=font_big, fill=(190, 190, 190))
            else:
                p = int(probs[k].argmax())
                color = (60, 220, 90) if p == v["label"] else (255, 70, 70)
                mark = "O" if p == v["label"] else "X"
                d.text((16, 44), f"{mark} {name(class_names[p])}  {probs[k, p]:.0%}", font=font_big, fill=color)
                for i, c in enumerate(class_names):          # probability bars
                    y = 96 + i * 18
                    d.rectangle([16, y + 4, 16 + int(200 * probs[k, i]), y + 14],
                                fill=color if i == p else (150, 150, 150))
                    d.text((226, y - 1), f"{name(c)} {probs[k, i]:.2f}", font=font_tiny,
                           fill=(230, 230, 230))
            d.text((16, H - 34), f"{FINAL_MODEL} {EXPERIMENTS[FINAL_MODEL]['model'].upper()} · {v['key']}",
                   font=font_tiny, fill=(230, 230, 230))
            writer.write(cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR))
        cap.release()
    writer.release()
    print(f"Demo video saved → {out_path}")


# =====================================================================
# 3) Unity CSV (Assignment 2 format, feet on the ground)
# =====================================================================
def export_unity_csv(motion, output_path):
    seq = motion.copy()
    seq[:, :, 1] -= seq[:, [27, 28, 29, 30, 31, 32], 1].min(axis=1)[:, None]
    T = len(seq)
    xyz = seq.reshape(-1, 3)
    df = pd.DataFrame({"frame": np.repeat(np.arange(T), 33), "landmark": np.tile(np.arange(33), T),
                       "x": xyz[:, 0], "y": xyz[:, 1], "z": xyz[:, 2], "visibility": 1.0})
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with open(LABEL_PATH, "r", encoding="utf-8") as f:
        labels = json.load(f)
    class_names = sorted(labels, key=labels.get)

    videos = []
    for path in sorted(TEST_DIR.glob("*/*.npz")):
        cls = path.parent.name
        out = video_windows(path)
        if cls not in labels or out is None:
            print(f"skip {cls}/{path.name} (unknown class or shorter than 1 s)")
            continue
        wins, starts, idle, motion = out
        videos.append({"key": f"{cls}/{path.name}", "cls": cls, "file": path.name, "label": labels[cls],
                       "wins": wins, "starts": starts, "idle": idle, "motion": motion})
        print(f"{cls:16s} {path.name:12s} windows {len(wins):3d} (idle {int(idle.sum())})")
    if not videos:
        print(f"No test keypoints in {TEST_DIR}/<class>/ (run p1 with the test rows first)")
        return

    demo_probs = evaluate(videos, class_names, device)

    # Unity CSV with the final model's video-level prediction
    for v in videos:
        if v["key"] in demo_probs:
            pred = class_names[int(demo_probs[v["key"]][~v["idle"]].mean(0).argmax())] \
                if (~v["idle"]).any() else "idle"
            for old in UNITY_DIR.glob(f"{v['cls']}_{Path(v['file']).stem}_*.csv"):   # [ADDED] earlier prediction
                old.unlink()
            export_unity_csv(v["motion"], UNITY_DIR / f"{v['cls']}_{Path(v['file']).stem}_{pred}.csv")
    print(f"Unity CSV saved → {UNITY_DIR}")

    if MAKE_DEMO:
        make_demo(videos, demo_probs, class_names)

    if VISUALIZE:
        from utils.viser_test import PoseViser
        v = next((v for v in videos if v["key"] == VIEW_VIDEO), videos[0])
        probs = demo_probs.get(v["key"])
        pred = class_names[int(probs.mean(0).argmax())] if probs is not None else "?"
        vis = PoseViser(fps=FPS)
        vis.server.gui.add_text("Video", initial_value=v["key"], disabled=True)
        vis.server.gui.add_text("Predicted Action", initial_value=pred, disabled=True)
        vis.server.gui.add_number("Confidence", initial_value=float(probs.mean(0).max()) if probs is not None else 0.0,
                                  disabled=True)
        vis.play_sequence(v["motion"])


if __name__ == "__main__":
    main()
