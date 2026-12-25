from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

from dataset import load_mnist_splits, colorize_red_blue
from baseline import get_models
from metrics import flatten_images, colorize_all_single

RESULTS_DIR = Path("results")
FIG_DIR = RESULTS_DIR / "figures"

MODEL_ORDER = ["Logistic Regression", "Decision Tree", "Random Forest"]
METHOD_ORDER = [
    "No Fix (Baseline)",
    "Sample Weighting",
    "Both-color Augmentation",
]

MODEL_COLORS = {
    "Logistic Regression": "#1f77b4",
    "Decision Tree": "#ff7f0e",
    "Random Forest": "#2ca02c",
}
TEST_STYLES = [
    ("id_acc_pct", "ID (Same Corr)", "#1f77b4", "o", "-"),
    ("rand_acc_pct", "Randomized (50%)", "#ff7f0e", "s", "-"),
    ("rev_acc_pct", "Reversed (0%)", "#d62728", "^", "-"),
    ("neutral_acc_pct", "Neutral (0.5v,0,0.5v)", "#9467bd", "D", "--"),
]
METHOD_COLORS = {
    "No Fix (Baseline)": "#d62728",
    "Sample Weighting": "#1f77b4",
    "Both-color Augmentation": "#2ca02c",
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.grid": True,
    "grid.alpha": 0.25,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def load_csv(filename):
    path = RESULTS_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"{path} nahi sapadli! Aadhi corresponding step run kar.")
    return pd.read_csv(path)


def plot_fig1_sweep_accuracy(sweep_df, baseline_df):
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9), sharey=True)
    x_ticks = [50, 70, 80, 90, 95, 99]

    for ax, model_name in zip(axes, MODEL_ORDER):
        sub = sweep_df[sweep_df["model"] == model_name].sort_values("corr_pct")
        x = sub["corr_pct"].to_numpy()

        for col, label, color, marker, ls in TEST_STYLES:
            mean = sub[f"{col}_mean"].to_numpy()
            std = sub[f"{col}_std"].fillna(0.0).to_numpy()
            ax.plot(x, mean, label=label, color=color, marker=marker,
                    linestyle=ls, linewidth=2.0, markersize=5.5)
            ax.fill_between(x, mean - std, mean + std, color=color, alpha=0.14)

        base_row = baseline_df[baseline_df["model"] == model_name]
        if not base_row.empty:
            base_acc = float(base_row["test_acc_pct"].iloc[0])
            ax.axhline(
                base_acc, color="#333333", linestyle=":", linewidth=1.6,
                label="Shape-only Baseline",
            )

        ax.set_title(model_name, fontsize=11.5, fontweight="bold")
        ax.set_xlabel("Train Color-Label Correlation (%)", fontsize=9.5)
        ax.set_xticks(x_ticks)
        ax.set_xlim(47, 101.5)
        ax.set_ylim(-2, 104)
        ax.tick_params(labelsize=8.5)

    axes[0].set_ylabel("Test Accuracy (%)", fontsize=10)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="lower center", ncol=5, frameon=False, fontsize=9
    )
    fig.suptitle(
        "Correlation Sweep (50%-99%): Accuracy Across 4 Test Shifts (Mean +/- SD, 3 seeds)",
        fontsize=13, fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0.08, 1, 0.92])
    out = FIG_DIR / "fig1_sweep_accuracy.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def plot_fig2_sweep_wga_cfr(sweep_df):
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.9))
    x_ticks = [50, 70, 80, 90, 95, 99]
    panels = [
        ("wga_rand_pct", "Worst-Group Accuracy on Randomized Test (%)", "A. Worst-Group Accuracy (WGA) - Higher is Better"),
        ("cfr_pct", "Counterfactual Flip Rate (%)", "B. Counterfactual Flip Rate (CFR) - Lower is Better"),
    ]
    markers = {"Logistic Regression": "o", "Decision Tree": "s", "Random Forest": "^"}

    for ax, (metric, ylabel, title) in zip(axes, panels):
        for model_name in MODEL_ORDER:
            sub = sweep_df[sweep_df["model"] == model_name].sort_values("corr_pct")
            x = sub["corr_pct"].to_numpy()
            mean = sub[f"{metric}_mean"].to_numpy()
            std = sub[f"{metric}_std"].fillna(0.0).to_numpy()
            ax.errorbar(
                x, mean, yerr=std, label=model_name,
                color=MODEL_COLORS[model_name], marker=markers[model_name],
                linewidth=2.1, markersize=6, capsize=3.5, elinewidth=1.2,
            )
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Train Color-Label Correlation (%)", fontsize=9.5)
        ax.set_ylabel(ylabel, fontsize=9.5)
        ax.set_xticks(x_ticks)
        ax.set_xlim(47, 101.5)
        ax.set_ylim(-3, 105)
        ax.tick_params(labelsize=8.5)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=9.5
    )
    fig.suptitle(
        "Shortcut Dependency vs. Train Correlation (Mean +/- SD, 3 seeds)",
        fontsize=13, fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0.08, 1, 0.91])
    out = FIG_DIR / "fig2_sweep_wga_cfr.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def plot_fig3_group_heatmap_99(sweep_df):
    sub99 = sweep_df[sweep_df["corr_pct"] == 99]
    group_cols = [
        ("even_red_acc_pct", "Even + Red\n(Aligned)"),
        ("even_blue_acc_pct", "Even + Blue\n(Minority)"),
        ("odd_red_acc_pct", "Odd + Red\n(Minority)"),
        ("odd_blue_acc_pct", "Odd + Blue\n(Aligned)"),
    ]

    means = np.zeros((len(MODEL_ORDER), len(group_cols)))
    stds = np.zeros_like(means)
    for r, model_name in enumerate(MODEL_ORDER):
        row = sub99[sub99["model"] == model_name]
        for c, (col, _) in enumerate(group_cols):
            means[r, c] = float(row[f"{col}_mean"].iloc[0])
            std_val = row[f"{col}_std"].iloc[0]
            stds[r, c] = 0.0 if pd.isna(std_val) else float(std_val)

    fig, ax = plt.subplots(figsize=(8.8, 4.6))
    ax.grid(False)
    im = ax.imshow(means, cmap="RdYlGn", vmin=0, vmax=100, aspect="auto")

    ax.set_xticks(np.arange(len(group_cols)))
    ax.set_xticklabels([g[1] for g in group_cols], fontsize=9.5)
    ax.set_yticks(np.arange(len(MODEL_ORDER)))
    ax.set_yticklabels(MODEL_ORDER, fontsize=10, fontweight="bold")

    ax.set_xticks(np.arange(-0.5, len(group_cols), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(MODEL_ORDER), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=2.5)
    ax.tick_params(which="minor", bottom=False, left=False)
    for spine in ax.spines.values():
        spine.set_visible(False)

    for r in range(means.shape[0]):
        for c in range(means.shape[1]):
            val, sd = means[r, c], stds[r, c]
            txt_color = "white" if (val < 28 or val > 78) else "#111111"
            ax.text(
                c, r, f"{val:.1f}%\n(+/-{sd:.1f})",
                ha="center", va="center", color=txt_color,
                fontsize=10, fontweight="bold",
            )

    cbar = fig.colorbar(im, ax=ax, pad=0.03)
    cbar.set_label("Group Accuracy (%)", fontsize=9.5)
    fig.suptitle(
        "Per-Group Accuracy on Randomized Test After 99%-Correlation Training",
        fontsize=12.5, fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    out = FIG_DIR / "fig3_group_heatmap_99.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def plot_fig4_mitigation_wga_cfr(mit_df):
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.6), sharex=True)
    x = np.arange(len(MODEL_ORDER))
    width = 0.26
    offsets = [-width, 0.0, width]

    rows_spec = [
        ("wga_rand_pct", "WGA (%) - Higher is Better"),
        ("cfr_pct", "CFR (%) - Lower is Better"),
    ]
    corrs = [95, 99]

    for r, (metric, ylabel) in enumerate(rows_spec):
        for c, corr_pct in enumerate(corrs):
            ax = axes[r, c]
            sub = mit_df[mit_df["corr_pct"] == corr_pct]

            for offset, method in zip(offsets, METHOD_ORDER):
                vals, errs = [], []
                for model_name in MODEL_ORDER:
                    m_row = sub[(sub["model"] == model_name) & (sub["method"] == method)]
                    vals.append(float(m_row[f"{metric}_mean"].iloc[0]))
                    sd = m_row[f"{metric}_std"].iloc[0]
                    errs.append(0.0 if pd.isna(sd) else float(sd))

                bars = ax.bar(
                    x + offset, vals, width=width, yerr=errs,
                    color=METHOD_COLORS[method], label=method,
                    edgecolor="white", linewidth=0.6,
                    error_kw={"elinewidth": 1.2, "capsize": 3},
                )
                for bar, v, e in zip(bars, vals, errs):
                    ax.text(
                        bar.get_x() + bar.get_width() / 2,
                        v + e + 1.8,
                        f"{v:.1f}",
                        ha="center", va="bottom", fontsize=7.8, fontweight="bold",
                    )

            metric_short = "WGA" if r == 0 else "CFR"
            ax.set_title(f"{metric_short} at {corr_pct}% Train Correlation", fontsize=11, fontweight="bold")
            ax.set_ylim(0, 115)
            ax.set_xticks(x)
            ax.set_xticklabels(MODEL_ORDER, fontsize=9.5)
            if c == 0:
                ax.set_ylabel(ylabel, fontsize=9.5)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=10
    )
    fig.suptitle(
        "Mitigation Comparison at 95% and 99% Correlation (Mean +/- SD, 3 seeds)",
        fontsize=13.5, fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0.05, 1, 0.94])
    out = FIG_DIR / "fig4_mitigation_wga_cfr.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def plot_fig5_mitigation_shift_acc(mit_df, baseline_df):
    fig, axes = plt.subplots(1, 3, figsize=(16.2, 5.2), sharey=True)
    sub99 = mit_df[mit_df["corr_pct"] == 99]
    test_cols = [
        ("id_acc_pct", "ID"),
        ("rand_acc_pct", "Randomized"),
        ("rev_acc_pct", "Reversed"),
        ("neutral_acc_pct", "Neutral"),
    ]
    x = np.arange(len(test_cols))
    width = 0.26
    offsets = [-width, 0.0, width]

    for ax, model_name in zip(axes, MODEL_ORDER):
        m_sub = sub99[sub99["model"] == model_name]

        for offset, method in zip(offsets, METHOD_ORDER):
            vals, errs = [], []
            row = m_sub[m_sub["method"] == method]
            for col, _ in test_cols:
                vals.append(float(row[f"{col}_mean"].iloc[0]))
                sd = row[f"{col}_std"].iloc[0]
                errs.append(0.0 if pd.isna(sd) else float(sd))

            bars = ax.bar(
                x + offset, vals, width=width, yerr=errs,
                color=METHOD_COLORS[method], label=method,
                edgecolor="white", linewidth=0.5,
                error_kw={"elinewidth": 1.1, "capsize": 2.5},
            )
            for bar, v, e in zip(bars, vals, errs):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    v + e + 1.5,
                    f"{v:.1f}",
                    ha="center", va="bottom", fontsize=6.5, rotation=90,
                )

        base_row = baseline_df[baseline_df["model"] == model_name]
        if not base_row.empty:
            base_acc = float(base_row["test_acc_pct"].iloc[0])
            ax.axhline(
                base_acc, color="#222222", linestyle=":", linewidth=1.6,
                label="Shape-only Baseline",
            )

        ax.set_title(model_name, fontsize=11.5, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels([t[1] for t in test_cols], fontsize=9)
        ax.set_ylim(0, 120)

    axes[0].set_ylabel("Test Accuracy (%)", fontsize=10)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=9.5
    )
    fig.suptitle(
        "99%-Correlation Mitigation: Accuracy Across All 4 Test Shifts (Mean +/- SD, 3 seeds)",
        fontsize=13, fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0.08, 1, 0.92])
    out = FIG_DIR / "fig5_mitigation_shift_acc.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def plot_fig6_error_analysis_grid():
    (X_tr, y_tr_b, _), _, (X_te, y_te_b, y_te_d) = load_mnist_splits()
    X_tr_99, _ = colorize_red_blue(X_tr, y_tr_b, corr=0.99, seed=100)

    rf = get_models(seed=0)["Random Forest"]
    rf.fit(flatten_images(X_tr_99), y_tr_b)

    X_red = colorize_all_single(X_te, color=0)
    X_blue = colorize_all_single(X_te, color=1)
    X_red_flat = flatten_images(X_red)
    X_blue_flat = flatten_images(X_blue)

    pred_red = rf.predict(X_red_flat)
    pred_blue = rf.predict(X_blue_flat)
    prob_red = rf.predict_proba(X_red_flat)[:, 1]   # P(Odd)
    prob_blue = rf.predict_proba(X_blue_flat)[:, 1]  # P(Odd)

    flipped = pred_red != pred_blue
    shortcut_flip = (pred_red == 0) & (pred_blue == 1)
    prob_shift = np.abs(prob_blue - prob_red)

    cfr_pct = float(np.mean(flipped) * 100.0)
    print(
        f"\n[Error Analysis] RF (99% corr, seed=0) CFR: {cfr_pct:.2f}% "
        f"({int(np.sum(flipped))}/{len(y_te_b)} flipped; "
        f"{int(np.sum(shortcut_flip))} followed Red->Even / Blue->Odd)"
    )
    print("Per-digit flip rate (All-Red vs All-Blue):")
    for d in range(10):
        d_mask = y_te_d == d
        d_flips = int(np.sum(flipped & d_mask))
        d_tot = int(np.sum(d_mask))
        print(f"  Digit {d}: {d_flips:3d}/{d_tot:3d} ({d_flips / d_tot * 100:5.1f}%)")

    def select_indices(target_parity, k=4):
        pool = np.where((y_te_b == target_parity) & shortcut_flip)[0]
        if len(pool) < k:
            extra = np.where((y_te_b == target_parity) & flipped & (~shortcut_flip))[0]
            pool = np.concatenate([pool, extra])
        if len(pool) < k:
            rest = np.where((y_te_b == target_parity) & (~flipped))[0]
            rest = rest[np.argsort(-prob_shift[rest])]
            pool = np.concatenate([pool, rest[: k - len(pool)]])
        ranked = pool[np.argsort(-prob_shift[pool])]
        return ranked[:k]

    even_idx = select_indices(target_parity=0, k=4)
    odd_idx = select_indices(target_parity=1, k=4)

    fig = plt.figure(figsize=(15.2, 5.8))
    gs = GridSpec(
        2, 11,
        width_ratios=[1, 1, 0.28, 1, 1, 0.28, 1, 1, 0.28, 1, 1],
        wspace=0.14, hspace=0.58,
    )
    pair_cols = [(0, 1), (3, 4), (6, 7), (9, 10)]

    for row, (parity_name, idxs) in enumerate([("Even", even_idx), ("Odd", odd_idx)]):
        for p_i, sample_i in enumerate(idxs):
            true_y = int(y_te_b[sample_i])
            true_d = int(y_te_d[sample_i])
            delta_p = float(prob_blue[sample_i] - prob_red[sample_i])

            pair_views = [
                (pair_cols[p_i][0], X_red[sample_i], int(pred_red[sample_i]), float(prob_red[sample_i]), "Red"),
                (pair_cols[p_i][1], X_blue[sample_i], int(pred_blue[sample_i]), float(prob_blue[sample_i]), "Blue"),
            ]
            for j, (col, img, pred, p_odd, cname) in enumerate(pair_views):
                ax = fig.add_subplot(gs[row, col])
                ax.grid(False)
                ax.imshow(img)
                ax.set_xticks([])
                ax.set_yticks([])

                is_ok = pred == true_y
                border_col = "#2ca02c" if is_ok else "#d62728"
                for spine in ax.spines.values():
                    spine.set_visible(True)
                    spine.set_color(border_col)
                    spine.set_linewidth(2.0)

                pred_lbl = "E" if pred == 0 else "O"
                mark = "✓" if is_ok else "✗"
                ax.set_title(
                    f"{cname} -> {pred_lbl} ({mark})\nP(O)={p_odd:.2f}",
                    fontsize=7.6,
                    color="#1a7a1a" if is_ok else "#b81d1d",
                    fontweight="bold",
                )
                if j == 0:
                    ax.set_xlabel(f"Digit {true_d} ({parity_name[0]})", fontsize=8, fontweight="bold")
                else:
                    ax.set_xlabel(f"ΔP(O)={delta_p:+.2f}", fontsize=7.6, color="#333333")

    fig.suptitle(
        f"Error Analysis: Counterfactual Color-Flip Pairs — Random Forest (99% Corr, seed=0, CFR={cfr_pct:.1f}%)\n"
        "Green border = Correct | Red border = Misclassified | Same shape shown All-Red vs All-Blue",
        fontsize=11.5, fontweight="bold",
    )
    fig.subplots_adjust(left=0.03, right=0.98, top=0.80, bottom=0.10)
    out = FIG_DIR / "fig6_error_analysis_grid.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    baseline_df = load_csv("baseline.csv")
    sweep_df = load_csv("sweep_summary.csv")
    mit_df = load_csv("mitigation_summary.csv")

    saved = [
        plot_fig1_sweep_accuracy(sweep_df, baseline_df),
        plot_fig2_sweep_wga_cfr(sweep_df),
        plot_fig3_group_heatmap_99(sweep_df),
        plot_fig4_mitigation_wga_cfr(mit_df),
        plot_fig5_mitigation_shift_acc(mit_df, baseline_df),
        plot_fig6_error_analysis_grid(),
    ]

    print("\nSaved 6 figures:")
    for p in saved:
        size_kb = p.stat().st_size / 1024.0
        print(f"  {p} ({size_kb:.1f} KB)")


if __name__ == "__main__":
    main()