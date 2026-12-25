from pathlib import Path
import time
import numpy as np
import pandas as pd

from dataset import load_mnist_splits, colorize_red_blue
from baseline import get_models
from metrics import flatten_images, evaluate_model

CORRELATIONS = [0.50, 0.70, 0.80, 0.90, 0.95, 0.99]
SEEDS = [0, 1, 2]
MODEL_ORDER = ["Logistic Regression", "Decision Tree", "Random Forest"]

METRIC_COLS = [
    "actual_train_corr_pct",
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
    "train_time_sec",
]


def main():
    (X_tr, y_tr, _), _, (X_te, y_te, _) = load_mnist_splits()
    rows = []

    total_runs = len(CORRELATIONS) * len(SEEDS) * len(MODEL_ORDER)
    done = 0
    sweep_start = time.perf_counter()
    print(
        f"Starting sweep: {len(CORRELATIONS)} corrs x {len(SEEDS)} seeds "
        f"x {len(MODEL_ORDER)} models = {total_runs} fits\n",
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

            for model_name, model in get_models(seed=seed).items():
                t0 = time.perf_counter()
                model.fit(X_tr_flat, y_tr)
                fit_sec = time.perf_counter() - t0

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
                    "model": model_name,
                    "corr": corr,
                    "corr_pct": corr_pct,
                    "seed": seed,
                    "actual_train_corr_pct": round(actual_train_corr, 2),
                    "train_time_sec": round(fit_sec, 2),
                }
                row.update(res)
                rows.append(row)

                done += 1
                print(
                    f"[{done:2d}/{total_runs}] corr={corr_pct}% seed={seed} | "
                    f"{model_name:20s} | ID:{res['id_acc_pct']:6.2f}% "
                    f"Rev:{res['rev_acc_pct']:6.2f}% "
                    f"WGA:{res['wga_rand_pct']:6.2f}% "
                    f"CFR:{res['cfr_pct']:6.2f}% ({fit_sec:.2f}s)",
                    flush=True,
                )

    raw_df = pd.DataFrame(rows)
    out_dir = Path("results")
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_path = out_dir / "sweep_raw.csv"
    raw_df.to_csv(raw_path, index=False)

    agg_spec = {}
    for col in METRIC_COLS:
        agg_spec[f"{col}_mean"] = (col, "mean")
        agg_spec[f"{col}_std"] = (col, "std")

    summary_df = (
        raw_df.groupby(["model", "corr_pct"], sort=False)
        .agg(**agg_spec)
        .reset_index()
    )
    summary_df["model_rank"] = summary_df["model"].map(
        {m: i for i, m in enumerate(MODEL_ORDER)}
    )
    summary_df = (
        summary_df.sort_values(["model_rank", "corr_pct"])
        .drop(columns=["model_rank"])
        .reset_index(drop=True)
        .round(2)
    )

    summary_path = out_dir / "sweep_summary.csv"
    summary_df.to_csv(summary_path, index=False)

    total_sec = time.perf_counter() - sweep_start
    print(f"\nDone in {total_sec:.1f}s")
    print(f"Saved raw results    : {raw_path} ({len(raw_df)} rows)")
    print(f"Saved summary results: {summary_path} ({len(summary_df)} rows)\n")

    print("=== SUMMARY (Mean +/- SD across 3 seeds) ===")
    for model_name in MODEL_ORDER:
        print(f"\n{model_name}")
        print(
            f"{'Corr':>5s} | {'ID %':>13s} | {'Rand %':>13s} | {'Rev %':>13s} "
            f"| {'Neut %':>13s} | {'WGA %':>13s} | {'CFR %':>13s} | {'Gap pp':>12s}"
        )
        print("-" * 107)
        sub = summary_df[summary_df["model"] == model_name]
        for _, r in sub.iterrows():
            print(
                f"{int(r['corr_pct']):4d}% | "
                f"{r['id_acc_pct_mean']:5.2f}±{r['id_acc_pct_std']:5.2f} | "
                f"{r['rand_acc_pct_mean']:5.2f}±{r['rand_acc_pct_std']:5.2f} | "
                f"{r['rev_acc_pct_mean']:5.2f}±{r['rev_acc_pct_std']:5.2f} | "
                f"{r['neutral_acc_pct_mean']:5.2f}±{r['neutral_acc_pct_std']:5.2f} | "
                f"{r['wga_rand_pct_mean']:5.2f}±{r['wga_rand_pct_std']:5.2f} | "
                f"{r['cfr_pct_mean']:5.2f}±{r['cfr_pct_std']:5.2f} | "
                f"{r['gen_gap_id_pp_mean']:5.2f}±{r['gen_gap_id_pp_std']:4.2f}"
            )


if __name__ == "__main__":
    main()