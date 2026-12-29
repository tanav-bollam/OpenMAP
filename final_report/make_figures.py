"""Generate every data figure of the final report from the run files in outputs/ and data/.

    .venv/Scripts/python final_report/make_figures.py

Writes SVG figures to final_report/figures/ and the numbers quoted in the text to final_report/numbers.json.
Nothing here trains or tunes a model; it only reads saved predictions (and runs inference once for UMAP).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
HERE = Path(__file__).resolve().parent
FIG = HERE / "figures"
CACHE = HERE / "cache"
OUT = ROOT / "outputs"

plt.rcParams.update({
    "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 9, "axes.titlesize": 9.5,
    "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "axes.spines.top": False, "axes.spines.right": False, "svg.fonttype": "path", "figure.dpi": 200,
})
COL = {"CNN": "#D55E00", "MERT": "#0072B2", "AST": "#009E73"}
RUNS = {
    "CNN": ["cnn", "cnn_s1", "cnn_s2", "cnn_s3"],
    "MERT": [f"sweep/base_s{i}" for i in range(1, 6)],
    "AST": ["ast", "ast_s1", "ast_s2"],
}


def save(fig, name):
    fig.savefig(FIG / f"{name}.svg", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("wrote", name)


def load_probs(run):
    z = np.load(OUT / run / "probs_test.npz")
    keys = list(z.keys())
    probs = z["probs"] if "probs" in keys else z[keys[0]]
    labels = z["labels"] if "labels" in keys else z[keys[1]]
    ids = z["track_ids"] if "track_ids" in keys else (z["ids"] if "ids" in keys else None)
    return probs, labels.astype(int), ids


def main():
    from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

    FIG.mkdir(exist_ok=True)
    CACHE.mkdir(exist_ok=True)
    genres = json.loads((ROOT / "data" / "genres_medium.json").read_text(encoding="utf-8"))
    if isinstance(genres, dict):
        genres = [g for g, _ in sorted(genres.items(), key=lambda kv: kv[1])]
    n = len(genres)
    df = pd.read_csv(ROOT / "data" / "splits_medium.csv")
    bad = {int(l.split()[0]) for l in (ROOT / "data" / "bad_tracks.txt").read_text(encoding="utf-8").splitlines()
           if l.strip() and l.split()[0].isdigit()}
    df = df[~df.track_id.isin(bad)]
    counts = df.pivot_table(index="genre", columns="split", values="track_id", aggfunc="count").fillna(0).astype(int)
    num: dict = {"genres": genres, "counts": counts.to_dict(orient="index")}

    # ------------------------------------------------------------ class counts
    order = counts.sort_values("training").index.tolist()
    fig, ax = plt.subplots(figsize=(6.2, 3.5))
    y = np.arange(len(order))
    ax.barh(y, counts.loc[order, "training"], color="#4C6A92")
    ax.set_xscale("log")
    ax.set_xlim(8, 14000)
    ax.set_yticks(y, order)
    for i, g in enumerate(order):
        ax.text(counts.loc[g, "training"] * 1.08, i, f"{counts.loc[g, 'training']:,}", va="center", fontsize=7.5)
    ax.set_xlabel("training tracks (log scale)")
    save(fig, "class_counts")

    # ------------------------------------------------------------ example spectrograms
    picks = ["Classical", "Rock", "Hip-Hop", "Electronic", "Folk", "Old-Time / Historic"]
    fig, axes = plt.subplots(2, 3, figsize=(6.4, 3.2), sharex=True, sharey=True)
    ids_used = {}
    for ax, g in zip(axes.flat, picks):
        tid = int(df[(df.split == "test") & (df.genre == g)].track_id.min())  # lowest id: no cherry-picking
        ids_used[g] = tid
        mel = np.load(ROOT / "data" / "mels" / f"{tid}.npy").astype(np.float32)
        ax.imshow(mel, origin="lower", aspect="auto", cmap="magma", extent=[0, 30, 0, 128])
        ax.set_title(g)
    for ax in axes[1]:
        ax.set_xlabel("time (s)")
    for ax in axes[:, 0]:
        ax.set_ylabel("mel band")
    fig.tight_layout()
    save(fig, "spectrograms")
    num["spectrogram_ids"] = ids_used

    # ------------------------------------------------------------ per-seed metrics from saved predictions
    prior = counts.loc[genres, "training"].to_numpy()
    per_genre, summary, probs_by = {}, {}, {}
    for model, runs in RUNS.items():
        f1s, ps, rs, accs, topk, macro, wf1, top3 = [], [], [], [], [], [], [], []
        probs_by[model] = []
        for run in runs:
            probs, labels, _ = load_probs(run)
            probs_by[model].append((probs, labels))
            pred = probs.argmax(1)
            p, r, f, s = precision_recall_fscore_support(labels, pred, labels=range(n), zero_division=0)
            f1s.append(f), ps.append(p), rs.append(r)
            ranks = (np.argsort(-probs, 1) == labels[:, None]).argmax(1)
            topk.append([(ranks < k).mean() for k in range(1, 6)])
            accs.append((pred == labels).mean())
            macro.append(f.mean())
            wf1.append((f * s).sum() / s.sum())
            top3.append((ranks < 3).mean())
        per_genre[model] = {"f1": np.mean(f1s, 0), "p": np.mean(ps, 0), "r": np.mean(rs, 0)}
        summary[model] = {k: [float(np.mean(v)), float(np.std(v, ddof=1))] for k, v in
                          (("acc", accs), ("top3", top3), ("macro_f1", macro), ("weighted_f1", wf1))}
        summary[model]["topk"] = np.mean(topk, 0).tolist()
    num["summary"] = summary
    num["per_genre"] = {m: {k: v.round(4).tolist() for k, v in d.items()} for m, d in per_genre.items()}
    _, _, s = precision_recall_fscore_support(probs_by["CNN"][0][1], probs_by["CNN"][0][0].argmax(1),
                                              labels=range(n), zero_division=0)[1:]
    num["support"] = s.tolist() if hasattr(s, "tolist") else s
    num["support"] = np.bincount(probs_by["CNN"][0][1], minlength=n).tolist()

    # ------------------------------------------------------------ macro-F1 with intervals (from the report tables)
    rows = [("CNN (4 seeds)", 0.465, 0.441, 0.485, COL["CNN"]),
            ("MERT + head (5 seeds)", 0.496, 0.471, 0.517, COL["MERT"]),
            ("AST, 8 frozen (3 seeds)", 0.533, 0.503, 0.561, COL["AST"]),
            ("AST, full fine-tune (1 run)", 0.531, 0.499, 0.559, "#66C2A5"),
            ("AST, 10 epochs (1 run)", 0.510, 0.482, 0.533, "#A6D8C9")]
    diffs = [("MERT − CNN", 0.031, 0.010, 0.050), ("AST − MERT", 0.038, 0.012, 0.064),
             ("AST − CNN", 0.068, 0.041, 0.096), ("AST full − AST", -0.003, -0.017, 0.012),
             ("AST 10 ep. − AST", -0.024, -0.046, -0.002)]
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.5, 2.4), gridspec_kw={"width_ratios": [1.15, 1], "wspace": 0.75})
    for i, (lab, m, lo, hi, c) in enumerate(rows[::-1]):
        a.errorbar(m, i, xerr=[[m - lo], [hi - m]], fmt="o", color=c, capsize=3, ms=5)
        a.text(m, i + 0.22, f"{m:.3f}", ha="center", fontsize=7.5)
    a.set_yticks(range(len(rows)), [r[0] for r in rows[::-1]])
    a.set_xlabel("test macro-F1 (95% interval)")
    a.set_title("(a) scores", loc="left")
    a.set_ylim(-0.5, len(rows) - 0.4)
    for i, (lab, m, lo, hi) in enumerate(diffs[::-1]):
        c = "#222222" if lo > 0 or hi < 0 else "#999999"
        b.errorbar(m, i, xerr=[[m - lo], [hi - m]], fmt="s", color=c, capsize=3, ms=4)
        b.text(m, i + 0.22, f"{m:+.3f}", ha="center", fontsize=7.5)
    b.axvline(0, color="#888", lw=0.8, ls="--")
    b.set_yticks(range(len(diffs)), [d[0] for d in diffs[::-1]])
    b.set_xlabel("paired difference in macro-F1")
    b.set_title("(b) differences", loc="left")
    b.set_ylim(-0.5, len(diffs) - 0.4)
    save(fig, "results_ci")

    # ------------------------------------------------------------ per-genre heatmap
    order_idx = np.argsort(-prior)
    M = np.stack([per_genre[m]["f1"] for m in RUNS], 1)[order_idx]
    fig, ax = plt.subplots(figsize=(4.6, 4.7))
    ax.imshow(M, cmap="YlGnBu", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(3), list(RUNS))
    ax.xaxis.tick_top()
    ax.set_yticks(range(n), [f"{genres[i]}  ({prior[i]:,})" for i in order_idx])
    for r in range(n):
        for c in range(3):
            ax.text(c, r, f"{M[r, c]:.2f}", ha="center", va="center", fontsize=7.5,
                    color="white" if M[r, c] > 0.55 else "black")
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    save(fig, "per_genre")

    # ------------------------------------------------------------ F1 vs training count
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    for m, mk in zip(RUNS, ["o", "s", "^"]):
        ax.scatter(prior, per_genre[m]["f1"], s=22, marker=mk, color=COL[m], label=m, alpha=0.85)
    best = np.max(np.stack([per_genre[m]["f1"] for m in RUNS]), 0)
    off = {"Soul-RnB": (4, 8), "Spoken": (4, 6), "Rock": (0, 8), "Electronic": (-30, -22), "Classical": (7, -4),
           "Old-Time / Historic": (-34, 6), "Instrumental": (-2, 17), "Pop": (-30, -9), "Folk": (7, -9),
           "Hip-Hop": (-28, 8), "Experimental": (-12, 9), "International": (-28, 6), "Jazz": (-6, 7),
           "Country": (-26, 7), "Blues": (-6, 7), "Easy Listening": (-4, 7)}
    for i, g in enumerate(genres):
        ax.annotate(g, (prior[i], best[i]), textcoords="offset points", xytext=off.get(g, (3, 5)), fontsize=7)
    ax.set_xscale("log")
    ax.set_xlabel("training tracks (log scale)")
    ax.set_ylabel("test F1 (seed mean)")
    ax.set_ylim(-0.04, 1.08)
    ax.legend(frameon=False, loc="upper left")
    save(fig, "scarcity")

    # ------------------------------------------------------------ confusion matrices (seed 42)
    short = [g.replace("Old-Time / Historic", "Old-Time").replace("International", "Internat.") for g in genres]

    def conf(ax, run, title, annotate):
        probs, labels, _ = load_probs(run)
        C = confusion_matrix(labels, probs.argmax(1), labels=range(n)).astype(float)
        C /= np.maximum(C.sum(1, keepdims=True), 1)
        im = ax.imshow(C, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(n), short, rotation=90, fontsize=6.5 if not annotate else 7.5)
        ax.set_yticks(range(n), short, fontsize=6.5 if not annotate else 7.5)
        ax.set_title(title)
        if annotate:
            for r in range(n):
                for c in range(n):
                    if C[r, c] >= 0.05:
                        ax.text(c, r, f"{C[r, c]:.2f}"[1:] if C[r, c] < 0.995 else "1", ha="center", va="center",
                                fontsize=5.8, color="white" if C[r, c] > 0.5 else "black")
        return im, C

    fig, ax = plt.subplots(figsize=(5.4, 4.9))
    im, C = conf(ax, "ast", "AST (8 layers frozen), seed 42", True)
    ax.set_xlabel("predicted genre"), ax.set_ylabel("true genre")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    save(fig, "confusion_ast")
    pairs = [(C[r, c], genres[r], genres[c]) for r in range(n) for c in range(n) if r != c]
    num["ast_confusions"] = [(round(float(v), 3), a, b) for v, a, b in sorted(pairs, reverse=True)[:10]]

    fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.5), gridspec_kw={"wspace": 0.55})
    conf(axes[0], "cnn", "CNN, seed 42", False)
    conf(axes[1], "mert", "MERT + head, seed 42", False)
    save(fig, "confusion_cnn_mert")

    # ------------------------------------------------------------ training curves
    def metrics(run):
        return pd.read_csv(OUT / run / "metrics.csv")

    fig, axes = plt.subplots(2, 2, figsize=(6.4, 4.4))
    a = axes[0, 0]
    for k, run in enumerate(RUNS["CNN"]):
        m = metrics(run)
        a.plot(m.epoch, m.val_macro_f1, color=COL["CNN"], alpha=0.45 + 0.18 * k, lw=1)
    a.set_title("(a) CNN, four seeds", loc="left")
    a.set_ylabel("validation macro-F1")
    a = axes[0, 1]
    for k, run in enumerate(RUNS["MERT"]):
        m = metrics(run)
        a.plot(m.epoch, m.val_macro_f1, color=COL["MERT"], alpha=0.3 + 0.15 * k, lw=0.9)
    a.set_title("(b) MERT head, five seeds", loc="left")
    a = axes[1, 0]
    for run, lab, c, ls in [("ast", "frozen, seed 42", COL["AST"], "-"), ("ast_s1", "frozen, seed 1", COL["AST"], "--"),
                            ("ast_s2", "frozen, seed 2", COL["AST"], ":"), ("ast_full", "full fine-tune", "#222", "-"),
                            ("ast_e10", "10 epochs", "#CC79A7", "-")]:
        m = metrics(run)
        a.plot(m.epoch, m.val_macro_f1, color=c, ls=ls, label=lab, lw=1.1, marker=".", ms=4)
    a.set_title("(c) AST runs", loc="left")
    a.set_xlabel("epoch"), a.set_ylabel("validation macro-F1")
    a.legend(frameon=False, fontsize=6.8)
    a = axes[1, 1]
    m = metrics("ast_e10")
    a.plot(m.epoch, m.train_acc, label="training accuracy", color="#222", marker=".")
    a.plot(m.epoch, m.val_acc, label="validation accuracy", color=COL["AST"], marker=".")
    a.axvline(6, color="#888", ls="--", lw=0.8)
    a.set_title("(d) AST 10-epoch run overfits", loc="left")
    a.set_xlabel("epoch")
    a.legend(frameon=False)
    fig.tight_layout()
    save(fig, "curves")
    num["ast_e10_last"] = {"train_acc": float(m.train_acc.iloc[-1]), "val_acc": float(m.val_acc.iloc[-1])}

    # ------------------------------------------------------------ imbalance sweep
    sel = json.loads((OUT / "sweep" / "selection.json").read_text(encoding="utf-8"))
    names = {"base": r"$1/\sqrt{f}$ loss weights (chosen)", "noweight": "no weighting", "inv": r"$1/f$ loss weights",
             "sampler_sqrt": r"sampler, $1/\sqrt{f}$", "sampler_inv": r"sampler, $1/f$"}
    fig, ax = plt.subplots(figsize=(5.6, 2.9))
    for (v, table), c, mk in zip(sel["val_table"].items(), ["#222", "#0072B2", "#D55E00", "#009E73", "#CC79A7"],
                                 ["o", "s", "^", "D", "v"]):
        taus = [float(t) for t in table]
        vals = np.array([table[t] for t in table])
        ax.errorbar(taus, vals.mean(1), yerr=vals.std(1, ddof=1), label=names.get(v, v), color=c, marker=mk, ms=4,
                    capsize=2, lw=1.1)
    ax.set_xlabel(r"prior-correction strength $\tau$")
    ax.set_ylabel("validation macro-F1")
    ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5))
    save(fig, "sweep")

    # ------------------------------------------------------------ MERT layer weights
    lw = json.loads((OUT / "mert" / "summary.json").read_text())["layer_weights"]
    fig, ax = plt.subplots(figsize=(5.2, 2.2))
    ax.bar(range(len(lw)), lw, color=COL["MERT"])
    ax.axhline(1 / len(lw), color="#888", ls="--", lw=0.8)
    ax.text(12.4, 1 / len(lw) + 0.006, "uniform", ha="right", fontsize=7.5, color="#555")
    ax.set_xticks(range(len(lw)))
    ax.set_xlabel("MERT hidden state (0 = embedding output)")
    ax.set_ylabel("learned weight")
    save(fig, "layer_weights")
    num["layer_weights"] = lw

    # ------------------------------------------------------------ top-k and confidence (post hoc, descriptive)
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.4, 2.5), gridspec_kw={"wspace": 0.32})
    for m in RUNS:
        a.plot(range(1, 6), summary[m]["topk"], marker="o", ms=4, color=COL[m], label=m)
    a.set_xticks(range(1, 6))
    a.set_xlabel("k"), a.set_ylabel("share of tracks with true genre in top k")
    a.set_title("(a) top-k accuracy", loc="left")
    a.legend(frameon=False)
    thr_table = {}
    for m in RUNS:
        grid = np.linspace(0.0, 0.95, 60)
        cov = np.zeros_like(grid)
        acc = np.zeros_like(grid)
        for probs, labels in probs_by[m]:
            conf_, ok = probs.max(1), probs.argmax(1) == labels
            for i, t in enumerate(grid):
                keep = conf_ >= t
                cov[i] += keep.mean() / len(probs_by[m])
                acc[i] += (ok[keep].mean() if keep.any() else np.nan) / len(probs_by[m])
        b.plot(cov, acc, color=COL[m], label=m)
        thr_table[m] = {}
        for t in (0.5, 0.7, 0.8):
            cs, as_ = [], []
            for probs, labels in probs_by[m]:
                keep = probs.max(1) >= t
                cs.append(keep.mean()), as_.append((probs.argmax(1) == labels)[keep].mean())
            thr_table[m][str(t)] = [float(np.mean(cs)), float(np.mean(as_))]
    b.set_xlabel("share of tracks auto-labelled"), b.set_ylabel("accuracy on those tracks")
    b.set_title("(b) accept only confident predictions", loc="left")
    b.set_xlim(0, 1.02)
    save(fig, "usefulness")
    num["confidence"] = thr_table

    # ------------------------------------------------------------ UMAP of penultimate features
    emb_file = CACHE / "umap_embeddings.npz"
    if not emb_file.exists():
        import torch
        from torch.utils.data import DataLoader

        import engine
        from datasets import build_dataset
        from models import build_model

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        store = {}
        test = df[df.split == "test"].reset_index(drop=True)
        for key, run in (("CNN", "cnn"), ("MERT", "mert"), ("AST", "ast")):
            ck = torch.load(OUT / run / "best.pt", map_location=device, weights_only=False)
            cfg = ck["config"]
            model = build_model(cfg, n).to(device)
            model.load_state_dict(ck["model"])
            dl = DataLoader(build_dataset(cfg, test, train=False), batch_size=4, num_workers=0)
            probs, labels, emb = engine.predict(model, dl, device, engine.amp_dtype(cfg), return_embed=True)
            store[key] = emb
            store["labels"] = labels
            print(key, "embedded; accuracy check", round(float((probs.argmax(1) == labels).mean()), 3), flush=True)
            del model
            torch.cuda.empty_cache()
        np.savez_compressed(emb_file, **store)
    import umap

    z = np.load(emb_file)
    labels = z["labels"]
    top = ["Rock", "Electronic", "Experimental", "Hip-Hop", "Folk", "Instrumental", "Pop", "International",
           "Classical", "Old-Time / Historic"]
    cmap = plt.get_cmap("tab10")
    fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.45))
    for ax, m in zip(axes, RUNS):
        xy = umap.UMAP(n_neighbors=30, min_dist=0.2, random_state=42).fit_transform(z[m])
        other = ~np.isin(labels, [genres.index(g) for g in top])
        ax.scatter(*xy[other].T, s=1.2, color="#BBBBBB", linewidths=0, label="other (6 genres)", rasterized=True)
        for k, g in enumerate(top):
            sel_ = labels == genres.index(g)
            ax.scatter(*xy[sel_].T, s=1.2, color=cmap(k), linewidths=0, label=g, rasterized=True)
        ax.set_title(m)
        ax.set_xticks([]), ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True), sp.set_color("#CCC")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=4, frameon=False, markerscale=4, bbox_to_anchor=(0.5, -0.17),
               fontsize=7.5)
    fig.tight_layout()
    save(fig, "umap")

    (HERE / "numbers.json").write_text(json.dumps(num, indent=1), encoding="utf-8")
    print(json.dumps({"summary": summary, "confidence": thr_table, "ast_confusions": num["ast_confusions"]}, indent=1))
    for m in RUNS:
        print(m, dict(zip(genres, per_genre[m]["f1"].round(3).tolist())))


if __name__ == "__main__":
    main()
