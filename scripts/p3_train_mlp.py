from pathlib import Path
import json   # [ADDED]
import sys    # [ADDED]

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "dataset"
MODEL_DIR = ROOT / "checkpoints"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR = ROOT / "results"            # [ADDED] tables and figures for the report
RESULT_DIR.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 16
EPOCHS = 30
LEARNING_RATE = 0.001

# =====================================================================
# [ADDED] Experiments (one change at a time, see the report's experiment table)
#   E0: provided MLP, keypoints without post-processing, no augmentation
#   E1: + Assignment 2 post-processing                     (data changed)
#   E2: + augmentation (mirror, speed, noise)              (data changed)
#   E3: MLP -> 1D CNN over time (Inductive Bias)            (model changed)
# Datasets are made by:  python scripts/p2_create_dataset.py   (or ▶)
# =====================================================================
EXPERIMENTS = {
    "E0": {"model": "mlp", "dataset": "dataset_norefine_noaug"},
    "E1": {"model": "mlp", "dataset": "dataset_noaug"},
    "E2": {"model": "mlp", "dataset": "dataset"},
    "E3": {"model": "cnn", "dataset": "dataset"},
}
SEEDS = [42, 43, 44]   # every experiment is run 3 times → mean ± std


# TODO (Optional):
# Design a domain-specific model for your motion classification task.
class ActionMLP(nn.Module):
    def __init__(self, input_size=30 * 99, num_classes=2):
        super().__init__()

        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_size, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        return self.network(x)


# [ADDED] 1D CNN: the same small filter slides along the time axis.
# MLP flattens 30 frames into one long vector, so "frame 3 → frame 4" is
# no different from "frame 3 → frame 27". A convolution over time assumes
# that neighbouring frames belong together and that the same movement
# pattern can appear at any moment in the window (Inductive Bias, Week 12).
class ActionCNN1D(nn.Module):
    def __init__(self, num_features=99, num_classes=2, channels=64, kernel_size=5):
        super().__init__()

        self.network = nn.Sequential(
            nn.Conv1d(num_features, channels, kernel_size, padding=kernel_size // 2),
            nn.ReLU(),
            nn.Conv1d(channels, channels, kernel_size, padding=kernel_size // 2),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),     # average over time → (B, channels, 1)
            nn.Flatten(),
            nn.Linear(channels, num_classes)
        )

    def forward(self, x):
        # x: (B, 30, 99) → Conv1d wants (B, channels=99, time=30)
        return self.network(x.transpose(1, 2))


def build_model(name, num_classes, num_features=99):
    """[ADDED] used by p3 and p4 (num_features: 99 positions, 198 with velocities)"""
    if name == "mlp":
        return ActionMLP(input_size=30 * num_features, num_classes=num_classes)
    if name == "cnn":
        return ActionCNN1D(num_features=num_features, num_classes=num_classes)
    raise ValueError(f"Unknown model: {name}")


# [CHANGED] the original main() body, now one run = (experiment, seed)
def train_one(exp_name, model_name, data_dir, seed, labels, device):
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Load dataset
    X_train = np.load(data_dir / "X_train.npy")
    y_train = np.load(data_dir / "y_train.npy")
    X_val = np.load(data_dir / "X_val.npy")
    y_val = np.load(data_dir / "y_val.npy")

    train_dataset = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.long)
    )
    val_dataset = TensorDataset(
        torch.tensor(X_val, dtype=torch.float32),
        torch.tensor(y_val, dtype=torch.long)
    )

    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=BATCH_SIZE
    )

    # [CHANGED] num_classes=3 was hard-coded → number of labels
    model = build_model(model_name, len(labels), X_train.shape[2]).to(device)
    n_params = sum(p.numel() for p in model.parameters())

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    best_val_acc = -1.0
    best_epoch = 0
    ckpt_path = MODEL_DIR / f"{exp_name}_{model_name}_seed{seed}.pth"
    history = []   # [ADDED] learning curve

    for epoch in range(EPOCHS):

        # Training
        model.train()
        train_loss = 0.0
        train_correct = 0

        for X, y in train_loader:
            X, y = X.to(device), y.to(device)

            optimizer.zero_grad()

            logits = model(X)
            loss = criterion(logits, y)

            loss.backward()
            optimizer.step()

            train_loss += loss.item() * len(y)
            train_correct += (
                logits.argmax(dim=1) == y
            ).sum().item()

        # Validation
        model.eval()
        val_loss = 0.0
        val_correct = 0

        with torch.no_grad():
            for X, y in val_loader:
                X, y = X.to(device), y.to(device)

                logits = model(X)
                loss = criterion(logits, y)

                val_loss += loss.item() * len(y)
                val_correct += (
                    logits.argmax(dim=1) == y
                ).sum().item()

        train_loss /= len(train_dataset)
        val_loss /= len(val_dataset)

        train_acc = train_correct / len(train_dataset)
        val_acc = val_correct / len(val_dataset)
        history.append([epoch + 1, train_loss, train_acc, val_loss, val_acc])

        print(
            f"  Epoch {epoch + 1:02d}/{EPOCHS} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_acc:.3f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_acc:.3f}"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch + 1

            torch.save(
                model.state_dict(),
                ckpt_path
            )

    # [ADDED] predictions of the best checkpoint on the validation set
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.eval()
    with torch.no_grad():
        y_pred = model(torch.tensor(X_val, dtype=torch.float32).to(device)).argmax(dim=1).cpu().numpy()

    return {
        "seed": seed,
        "best_val_acc": best_val_acc,
        "best_epoch": best_epoch,
        "final_train_acc": history[-1][2],
        "final_val_acc": history[-1][4],
        "n_params": n_params,
        "train_windows": len(train_dataset),
        "history": history,
        "y_val": y_val.tolist(),
        "y_pred": y_pred.tolist(),
        "checkpoint": ckpt_path.name,
    }


# [ADDED] figures for the report (template code for the confusion matrix)
def save_figures(exp_name, runs, class_names):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
    except ImportError:
        print("  (matplotlib / scikit-learn not installed → figures skipped)")
        return

    out = RESULT_DIR / exp_name
    out.mkdir(parents=True, exist_ok=True)

    # confusion matrix, 3 seeds added together
    y_true = sum((r["y_val"] for r in runs), [])
    y_pred = sum((r["y_pred"] for r in runs), [])
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    ConfusionMatrixDisplay(cm, display_labels=class_names).plot(
        cmap="Blues", xticks_rotation=30, colorbar=False)
    plt.title(f"{exp_name} validation (3 seeds summed)")
    plt.tight_layout()
    plt.savefig(out / "confusion_matrix.png", dpi=150)
    plt.close()

    # learning curves (mean over seeds)
    h = np.array([r["history"] for r in runs])   # (seeds, epochs, 5)
    ep = h[0, :, 0]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    for col, name in [(1, "train"), (3, "val")]:
        ax[0].plot(ep, h[:, :, col].mean(0), label=name)
    for col, name in [(2, "train"), (4, "val")]:
        m, s = h[:, :, col].mean(0), h[:, :, col].std(0)
        ax[1].plot(ep, m, label=name)
        ax[1].fill_between(ep, m - s, m + s, alpha=0.2)
    ax[0].set_title("Loss"); ax[1].set_title("Accuracy (mean ± std)")
    for a in ax:
        a.set_xlabel("epoch"); a.legend(); a.grid(alpha=0.3)
    plt.suptitle(exp_name)
    plt.tight_layout()
    plt.savefig(out / "learning_curve.png", dpi=150)
    plt.close()


# [ADDED] all experiments in one figure (report: how each change helped)
def save_comparison():
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return

    S = {}
    for name in EXPERIMENTS:
        path = RESULT_DIR / name / "summary.json"
        if path.exists():
            with open(path, encoding="utf-8") as f:
                S[name] = json.load(f)
    if len(S) < 2:
        return

    names = list(S)
    colors = ["#9a9893", "#c9b38a", "#2a78d6", "#eb6834", "#2e9e6b", "#8a5cc2"]
    col = {n: colors[i % len(colors)] for i, n in enumerate(names)}
    label = {n: f"{n} {S[n]['model'].upper()}, {S[n]['dataset']}" for n in names}

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    for n in names:
        h = np.array([r["history"] for r in S[n]["runs"]])   # (seeds, epochs, 5)
        ep = h[0, :, 0]
        m, s = h[:, :, 4].mean(0), h[:, :, 4].std(0)
        ax[0].plot(ep, m, color=col[n], label=label[n])
        ax[0].fill_between(ep, m - s, m + s, color=col[n], alpha=0.12)
        ax[1].plot(ep, h[:, :, 3].mean(0), color=col[n], label=label[n])
    ax[0].set_title("Validation accuracy per epoch (mean ± std)")
    ax[0].set_xlabel("epoch")
    ax[0].legend(fontsize=8)
    ax[1].set_title("Validation loss per epoch (lower = better)")
    ax[1].set_xlabel("epoch")
    ax[1].set_yscale("log")
    ax[1].legend(fontsize=8)

    best = [S[n]["val_acc_mean"] for n in names]
    best_std = [S[n]["val_acc_std"] for n in names]
    last = [float(np.mean([r["final_val_acc"] for r in S[n]["runs"]])) for n in names]
    x = np.arange(len(names))
    w = 0.38
    ax[2].bar(x - w / 2, best, w, yerr=best_std, capsize=3,
              color=[col[n] for n in names], label="best epoch (saved model)")
    ax[2].bar(x + w / 2, last, w, alpha=0.45,
              color=[col[n] for n in names], label=f"last epoch ({EPOCHS})")
    for i in range(len(names)):
        ax[2].text(x[i] - w / 2, best[i] + 0.03, f"{best[i]:.2f}", ha="center", fontsize=9)
        ax[2].text(x[i] + w / 2, last[i] + 0.03, f"{last[i]:.2f}", ha="center", fontsize=9)
    ax[2].set_xticks(x, names)
    ax[2].set_ylim(0, 1.08)
    ax[2].set_title("Validation accuracy: best vs last epoch")
    ax[2].legend(fontsize=8, loc="upper left")

    for a in ax:
        a.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(RESULT_DIR / "experiment_comparison.png", dpi=150)
    plt.close()


def run_experiment(exp_name, device):
    cfg = EXPERIMENTS[exp_name]
    data_dir = ROOT / "data" / cfg["dataset"]
    if not (data_dir / "X_train.npy").exists():
        print(f"\n[{exp_name}] skipped: {data_dir} not found "
              f"(run: python scripts/p2_create_dataset.py)")
        return None

    with open(data_dir / "labels.json", encoding="utf-8") as f:
        labels = json.load(f)
    class_names = sorted(labels, key=labels.get)

    print(f"\n{'=' * 60}\n{exp_name}: model={cfg['model']}  data={cfg['dataset']}\n{'=' * 60}")
    runs = []
    for seed in SEEDS:
        print(f"\n[{exp_name}] seed {seed}")
        runs.append(train_one(exp_name, cfg["model"], data_dir, seed, labels, device))

    acc = np.array([r["best_val_acc"] for r in runs])
    gap = np.array([r["final_train_acc"] - r["final_val_acc"] for r in runs])

    # per-class validation accuracy (mean over seeds)
    per_class = {}
    for i, name in enumerate(class_names):
        accs = []
        for r in runs:
            yt, yp = np.array(r["y_val"]), np.array(r["y_pred"])
            if (yt == i).any():
                accs.append(float((yp[yt == i] == i).mean()))
        per_class[name] = float(np.mean(accs)) if accs else None

    summary = {
        "experiment": exp_name, **cfg,
        "val_acc_mean": float(acc.mean()), "val_acc_std": float(acc.std()),
        "train_val_gap_mean": float(gap.mean()),
        "per_class_val_acc": per_class,
        "n_params": runs[0]["n_params"],
        "train_windows": runs[0]["train_windows"],
        "hyperparameters": {"batch_size": BATCH_SIZE, "epochs": EPOCHS,
                            "lr": LEARNING_RATE, "optimizer": "Adam", "seeds": SEEDS},
        "labels": labels,
        "runs": runs,
    }
    out = RESULT_DIR / exp_name
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    save_figures(exp_name, runs, class_names)

    print(f"\n[{exp_name}] val acc = {acc.mean():.3f} ± {acc.std():.3f}  "
          f"(seeds: {', '.join(f'{a:.3f}' for a in acc)})")

    # [ADDED] previous experiment's checkpoints on THIS validation set (fair comparison)
    prev = cfg.get("compare_with")
    if prev:
        X_val = torch.tensor(np.load(data_dir / "X_val.npy"), dtype=torch.float32).to(device)
        y_val = np.load(data_dir / "y_val.npy")
        prev_acc = []
        for seed in SEEDS:
            ckpt = MODEL_DIR / f"{prev}_{EXPERIMENTS[prev]['model']}_seed{seed}.pth"
            if not ckpt.exists():
                continue
            # the previous model may use fewer input features (e.g. positions only)
            n_feat = np.load(ROOT / "data" / EXPERIMENTS[prev]["dataset"] / "X_val.npy",
                             mmap_mode="r").shape[2]
            m = build_model(EXPERIMENTS[prev]["model"], len(labels), n_feat).to(device)
            m.load_state_dict(torch.load(ckpt, map_location=device))
            m.eval()
            with torch.no_grad():
                pred = m(X_val[:, :, :n_feat]).argmax(dim=1).cpu().numpy()
            prev_acc.append(float((pred == y_val).mean()))
        if prev_acc:
            pa = np.array(prev_acc)
            summary["compare"] = {"experiment": prev, "val_acc_mean": float(pa.mean()),
                                  "val_acc_std": float(pa.std())}
            with open(out / "summary.json", "w", encoding="utf-8") as f:
                json.dump(summary, f, indent=2, ensure_ascii=False)
            print(f"[{exp_name}] same validation set, {prev} model: "
                  f"{pa.mean():.3f} ± {pa.std():.3f}   vs   {exp_name}: {acc.mean():.3f} ± {acc.std():.3f}")
    return summary


def main():
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print("Device:", device)

    # [ADDED] choose experiments on the command line, e.g.  python p3_train_mlp.py E0 E3
    names = [a for a in sys.argv[1:] if a in EXPERIMENTS] or list(EXPERIMENTS)

    summaries = [s for s in (run_experiment(n, device) for n in names) if s]

    # [ADDED] experiment table for the report (merged with earlier runs)
    table_path = RESULT_DIR / "experiments.csv"
    rows = {}
    if table_path.exists():
        for line in table_path.read_text(encoding="utf-8-sig").splitlines()[1:]:
            rows[line.split(",")[0]] = line
    for s in summaries:
        pc = s["per_class_val_acc"]
        rows[s["experiment"]] = ",".join([
            s["experiment"], s["model"], s["dataset"], str(s["train_windows"]),
            str(s["n_params"]), f"{s['val_acc_mean']:.3f}", f"{s['val_acc_std']:.3f}",
            f"{s['train_val_gap_mean']:.3f}",
            *[("" if pc[c] is None else f"{pc[c]:.2f}") for c in sorted(pc)],
        ])
    if summaries:
        class_cols = sorted(summaries[0]["per_class_val_acc"])
        header = ("experiment,model,dataset,train_windows,params,val_acc_mean,"
                  "val_acc_std,train_val_gap," + ",".join(class_cols))
        table_path.write_text(
            header + "\n" + "\n".join(rows[k] for k in sorted(rows)) + "\n",
            encoding="utf-8-sig")

    save_comparison()   # [ADDED] results/experiment_comparison.png

    print("\nTraining completed.")
    print(f"\n{'exp':4s} {'model':5s} {'dataset':24s} {'val acc':>15s}")
    for s in summaries:
        print(f"{s['experiment']:4s} {s['model']:5s} {s['dataset']:24s} "
              f"{s['val_acc_mean']:.3f} ± {s['val_acc_std']:.3f}")
    print(f"\nTable:   {table_path}")
    print(f"Figures: {RESULT_DIR}/<experiment>/  and  {RESULT_DIR / 'experiment_comparison.png'}")


if __name__ == "__main__":
    main()
