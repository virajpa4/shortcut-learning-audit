from pathlib import Path
import time
import numpy as np
import pandas as pd

from dataset import load_mnist_splits, colorize_red_blue
from baseline import get_models
from metrics import flatten_images, evaluate_model

CORRELATIONS = [0.95, 0.99]
SEEDS = [0, 1, 2]
MODEL_ORDER = ["Logistic Regression", "Decision Tree", "Random Forest"]
METHOD_ORDER = [
    "No Fix (Baseline)",
    "Sample Weighting",
    "Both-color Augmentation",
]

METRIC_COLS = [
    "train_acc_pct",
    "id_acc_pct",
    "rand_acc_pct",
    "rev_acc_pct",
    "neutral_acc_pct",
    "gen_gap_id_pp",
    "shift_drop_rev_pp",
    "wga_rand_pct",
    "cfr_pct",
    "even_red_acc_pct",
    "even_blue_acc_pct",
    "odd_red_acc_pct",
    "odd_blue_acc_pct",
    "max_sample_weight",
    "train_time_sec",
]


def compute_group_weights(y_binary, colors):
    groups = [(0, 0), (0, 1), (1, 0), (1, 1)]
    masks = [(y_binary == y) & (colors == c) for y, c in groups]
    counts = [int(np.sum(m)) for m in masks]
    n_active_groups = sum(1 for cnt in counts if cnt > 0)
    n_total = len(y_binary)

    weights = np.ones(n_total, dtype=np.float64)
    for mask, cnt in zip(masks, counts):
        if cnt > 0:
            weights[mask] = n_total / (n_active_groups * cnt)
    return weights


def build_both_color_augmentation(X_gray, y_binary, seed=0):
    n = len(X_gray)
    X_aug = np.zeros((2 * n, 28, 28, 3), dtype=np.float32)
    X_aug[:n, :, :, 0] = X_gray  # Red copy: (v, 0, 0)
    X_aug[n:, :, :, 2] = X_gray  # Blue copy: (0, 0, v)
    y_aug = np.concatenate([y_binary, y_binary], axis=0)

    rng = np.random.default_rng(seed)
    perm = rng.permutation(2 * n)
    return X_aug[perm], y_aug[perm]


def main():
    (X_tr, y_tr, _), _, (X_te, y_te, _) = load_mnist_splits()
    rows = []

    total_runs = (
        len(CORRELATIONS) * len(SEEDS) * len(METHOD_ORDER) * len(MODEL_ORDER)
    )
    done = 0
    start_all = time.perf_counter()
    print(
        f"Starting mitigation run: {len(CORRELATIONS)} corrs x {len(SEEDS)} seeds "
        f"x {len(METHOD_ORDER)} methods x {len(MODEL_ORDER)} models = {total_runs} fits\n",
        flush=True,
    )

    for corr in CORRELATIONS:
        corr_pct = int(round(corr * 100))
        for seed in SEEDS:
            train_color_seed = 100 + seed
            eval_color_seed = 500 + seed * 10

            X_tr_rgb, c_tr = colorize_red_blue(
                X_tr, y_tr, corr=corr, seed=train_color_seed
            )
            X_tr_flat = flatten_images(X_tr_rgb)
            actual_train_corr = float(np.mean(c_tr == y_tr) * 100.0)
            sample_weights = compute_group_weights(y_tr, c_tr)

            X_aug, y_aug = build_both_color_augmentation(
                X_tr, y_tr, seed=300 + seed
            )
            X_aug_flat = flatten_images(X_aug)

            for method in METHOD_ORDER:
                for model_name, model in get_models(seed=seed).items():
                    t0 = time.perf_counter()
                    if method == "No Fix (Baseline)":
                        model.fit(X_tr_flat, y_tr)
                        max_w = 1.0
                    elif method == "Sample Weighting":
                        model.fit(X_tr_flat, y_tr, sample_weight=sample_weights)
                        max_w = float(sample_weights.max())
                    else:
                        model.fit(X_aug_flat, y_aug)
                        max_w = 1.0
                    fit_sec = time.perf_counter() - t0

                    # train_acc evaluated on original biased X_tr_rgb for apples-to-apples comparison
                    res = evaluate_model(
                        model=model,
                        X_train_rgb=X_tr_rgb,
                        y_train_bin=y_tr,
                        X_test_gray=X_te,
                        y_test_bin=y_te,
                        train_corr=corr,
                        seed=eval_color_seed,
                    )

                    row = {
                        "corr": corr,
                        "corr_pct": corr_pct,
                        "seed": seed,
                        "model": model_name,
                        "method": method,
                        "actual_train_corr_pct": round(actual_train_corr, 2),
                        "max_sample_weight": round(max_w, 2),
                        "train_time_sec": round(fit_sec, 2),
                    }
                    row.update(res)
                    rows.append(row)

                    done += 1
                    print(
                        f"[{done:2d}/{total_runs}] corr={corr_pct}% seed={seed} | "
                        f"{method:23s} | {model_name:19s} | "
                        f"ID:{res['id_acc_pct']:6.2f}% "
                        f"Rev:{res['rev_acc_pct']:6.2f}% "
                        f"WGA:{res['wga_rand_pct']:6.2f}% "
                        f"CFR:{res['cfr_pct']:6.2f}% ({fit_sec:.2f}s)",
                        flush=True,
                    )

            del X_aug, X_aug_flat, y_aug

    raw_df = pd.DataFrame(rows)
    out_dir = Path("results")
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_path = out_dir / "mitigation_raw.csv"
    raw_df.to_csv(raw_path, index=False)

    agg_spec = {}
    for col in METRIC_COLS:
        agg_spec[f"{col}_mean"] = (col, "mean")
        agg_spec[f"{col}_std"] = (col, "std")

    summary_df = (
        raw_df.groupby(["corr_pct", "model", "method"], sort=False)
        .agg(**agg_spec)
        .reset_index()
    )
    summary_df["model_rank"] = summary_df["model"].map(
        {m: i for i, m in enumerate(MODEL_ORDER)}
    )
    summary_df["method_rank"] = summary_df["method"].map(
        {m: i for i, m in enumerate(METHOD_ORDER)}
    )
    summary_df = (
        summary_df.sort_values(["corr_pct", "model_rank", "method_rank"])
        .drop(columns=["model_rank", "method_rank"])
        .reset_index(drop=True)
        .round(2)
    )

    summary_path = out_dir / "mitigation_summary.csv"
    summary_df.to_csv(summary_path, index=False)

    total_sec = time.perf_counter() - start_all
    print(f"\nDone in {total_sec:.1f}s")
    print(f"Saved raw results    : {raw_path} ({len(raw_df)} rows)")
    print(f"Saved summary results: {summary_path} ({len(summary_df)} rows)\n")

    print("=== MITIGATION SUMMARY (Mean +/- SD across 3 seeds) ===")
    for corr_pct in [95, 99]:
        print(f"\n--- Correlation: {corr_pct}% ---")
        for model_name in MODEL_ORDER:
            print(f"\n{model_name}")
            print(
                f"{'Method':24s} | {'ID %':>12s} | {'Rand %':>12s} | {'Rev %':>12s} "
                f"| {'Neut %':>12s} | {'WGA %':>12s} | {'CFR %':>12s}"
            )
            print("-" * 114)
            sub = summary_df[
                (summary_df["corr_pct"] == corr_pct)
                & (summary_df["model"] == model_name)
            ]
            for _, r in sub.iterrows():
                print(
                    f"{r['method']:24s} | "
                    f"{r['id_acc_pct_mean']:6.2f}±{r['id_acc_pct_std']:5.2f} | "
                    f"{r['rand_acc_pct_mean']:6.2f}±{r['rand_acc_pct_std']:5.2f} | "
                    f"{r['rev_acc_pct_mean']:6.2f}±{r['rev_acc_pct_std']:5.2f} | "
                    f"{r['neutral_acc_pct_mean']:6.2f}±{r['neutral_acc_pct_std']:5.2f} | "
                    f"{r['wga_rand_pct_mean']:6.2f}±{r['wga_rand_pct_std']:5.2f} | "
                    f"{r['cfr_pct_mean']:6.2f}±{r['cfr_pct_std']:5.2f}"
                )


if __name__ == "__main__":
    main()