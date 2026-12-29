# Shortcut Learning Audit on Colored MNIST

A reproducible, CPU-friendly empirical study measuring how classical machine learning models exploit spurious color shortcuts on **Colored MNIST (Even vs. Odd)**, how performance collapses under distribution shifts, and how two debiasing strategies (**Sample Weighting** and **Both-color Augmentation**) affect robustness across 3 random seeds.

**Author:** Viraj Yogesh Patil (Direct Second Year B.Tech AIML, DBATU — Shirpur, Maharashtra, India) | GitHub: `virajpa4`
**Release:** `v1.0` (December 25, 2026)

---

## 1. Research Question & Experimental Design

When digits are spuriously correlated with color during training (e.g., Even -> Red, Odd -> Blue), models can achieve high in-distribution accuracy by relying on color instead of digit shape. This project audits:

1. **Turning Point:** Across `50%, 70%, 80%, 90%, 95%, 99%` train color-label correlations, when do **Logistic Regression**, **Decision Tree**, and **Random Forest** switch from shape to color shortcuts?
2. **Stress Testing:** How does accuracy change across 4 paired test conditions built on the same digits?
3. **Mitigation:** At severe correlation (`95%` and `99%`), how do inverse group-frequency **Sample Weighting** and **Both-color Augmentation** compare on Worst-Group Accuracy (**WGA**) and Counterfactual Flip Rate (**CFR**)?

### Evaluation Test Sets & Metrics

| Component | Definition | What It Measures |
| --- | --- | --- |
| **ID (In-Distribution)** | Same color-label correlation as training | Apparent accuracy when shortcut still holds |
| **Randomized (`50%`)** | Red/Blue assigned randomly (50/50) | Performance when the shortcut cue is broken |
| **Reversed (`0%`)** | Opposite rule (Even -> Blue, Odd -> Red) | Collapse severity when the shortcut misleads |
| **Neutral (`0.5v, 0, 0.5v`)** | Purple channel split with matched brightness sum | Brightness-fair control without Red/Blue cue |
| **Worst-Group Accuracy (WGA)** | Lowest accuracy among the 4 `(label, color)` groups on Randomized test | Minority-group robustness (higher is better) |
| **Counterfactual Flip Rate (CFR)** | % of test digits whose prediction flips between All-Red and All-Blue | Direct causal reliance on color (lower is better) |
| **Generalization Gap** | `Train Acc - ID Test Acc` (percentage points, `pp`) | Overfitting indicator |

---

## 2. Reproducible Setup & Parameters

- **Source Data:** Standard MNIST (`mnist.npz`, 60,000 official train / 10,000 official test, normalized to `0.0–1.0`).
- **Stratified Subsample (`seed=42`):** `12,000` train / `3,000` val (reserved during baseline) / `5,000` test — zero train/test overlap, sized for stable CPU runs.
- **Label Task:** Binary parity (`y = digit % 2`: `0 = Even`, `1 = Odd`).
- **Models (`src/baseline.py`):**
  - `LogisticRegression(max_iter=1000)`
  - `DecisionTreeClassifier(max_depth=5)`
  - `RandomForestClassifier(n_estimators=100, max_depth=16, n_jobs=-1)`
- **Sweep & Seeds (`src/run_sweep.py`):** 6 correlations (`50, 70, 80, 90, 95, 99%`) × 3 seeds (`0, 1, 2`) × 3 models = **54 fits**. Train color seeds `100 + seed`; evaluation color seeds `500 + seed * 10`.
- **Mitigation (`src/run_mitigation.py`):** `95%` and `99%` × 3 seeds × 3 methods (`No Fix (Baseline)`, `Sample Weighting`, `Both-color Augmentation`) × 3 models = **54 fits**. `Sample Weighting` balances active `(label, color)` groups using `w_g = N / (K * n_g)`; `Both-color Augmentation` pairs every training image as both Red and Blue (`24,000` shuffled samples). Training accuracy is evaluated on the original biased training split for apples-to-apples comparison.

- **Total saved experiment fits:** 54 sweep fits + 54 mitigation fits + 3 grayscale baseline fits = **111 fits**. The 108 sweep/mitigation fits are distinct from the 3 grayscale baseline fits.

---

## 3. Dataset Sanity Checks & Shape-Only Baseline

### Dataset Integrity (`src/dataset.py`)
- **50% Correlation Check (`n=12,000`):** `Even+Red: 2,941`, `Even+Blue: 2,958`, `Odd+Red: 3,032`, `Odd+Blue: 3,069` (actual: `50.08%`).
- **99% Correlation Check (`n=12,000`):** `Even+Red: 5,847`, `Even+Blue: 52`, `Odd+Red: 81`, `Odd+Blue: 6,020` (actual: `98.89%`).
- **Neutral Brightness Sum Ratio:** `1.00` (expected `1.00`), confirming matched intensity between Neutral and Red/Blue inputs.

### Shape-Only Grayscale Baseline (`results/baseline.csv`, `seed=42`)

| Model | Train Acc | Val Acc | Test Acc | Gen Gap (`pp`) | Train Time |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Logistic Regression** | 90.92% | 89.47% | 89.26% | 1.67 | 1.65s |
| **Decision Tree (`max_depth=5`)** | 88.56% | 88.23% | 88.40% | 0.16 | 2.14s |
| **Random Forest (`100` trees, `max_depth=16`)** | 99.95% | 95.97% | 96.26% | 3.69 | 2.43s |

*Configuration note:* The committed `results/baseline.csv` records the Decision Tree with `max_depth=5`. The README and code now describe that same configuration. Do not compare it with earlier `max_depth=16` figures unless the corresponding run, configuration, and output file are preserved and clearly labeled.

---

## 4. Saved Outputs & Figures

### CSV Outputs (`results/`)
- `baseline.csv` — 3 rows: grayscale shape-only benchmark (`LR`, `DT`, `RF`).
- `sweep_raw.csv` — 54 rows: per-seed correlation sweep metrics.
- `sweep_summary.csv` — 18 rows: Mean ± SD across 3 seeds for all correlations and models.
- `mitigation_raw.csv` — 54 rows: per-seed mitigation comparison metrics.
- `mitigation_summary.csv` — 18 rows: Mean ± SD across 3 seeds at `95%` and `99%`.

### Generated Figures (`results/figures/`)

| File | Description |
| --- | --- |
| `sample_digits.png` | Visual check: 50% random, 99% shortcut, and Neutral `(0.5v, 0, 0.5v)` digits |
| `fig1_sweep_accuracy.png` | Accuracy across all 4 test shifts (`50%–99%`) vs. shape-only baseline |
| `fig2_sweep_wga_cfr.png` | WGA and CFR curves showing shortcut dependency vs. train correlation |
| `fig3_group_heatmap_99.png` | Per-group accuracy heatmap on Randomized test after 99%-correlation training |
| `fig4_mitigation_wga_cfr.png` | WGA and CFR bar comparison (`No Fix`, `Sample Weighting`, `Both-color Aug`) |
| `fig5_mitigation_shift_acc.png` | 99%-correlation accuracy across all 4 test shifts after mitigation |
| `fig6_error_analysis_grid.png` | Counterfactual All-Red vs. All-Blue flip pairs for Random Forest (`99%`, `seed=0`) |

---

## 5. Project Structure

```text
shortcut-learning-audit/
├── data/                       # gitignored (mnist.npz downloaded locally)
├── docs/
│   └── teammate_handoff.md     # 1-page plain-English collaborator summary
├── results/
│   ├── baseline.csv
│   ├── sweep_raw.csv
│   ├── sweep_summary.csv
│   ├── mitigation_raw.csv
│   ├── mitigation_summary.csv
│   └── figures/                # sample_digits.png + fig1..fig6 PNGs
├── src/
│   ├── day1_load_mnist.py      # downloads/verifies mnist.npz
│   ├── dataset.py              # stratified splits, Red/Blue & Neutral colorizers
│   ├── baseline.py             # shape-only LR, DT, RF benchmark
│   ├── metrics.py              # 4 test sets, WGA, CFR, Gen Gap + sanity checks
│   ├── run_sweep.py            # 50-99% correlation sweep (3 seeds)
│   ├── run_mitigation.py       # sample weighting vs. both-color augmentation
│   └── make_plots.py           # generates fig1..fig6 & error analysis
├── .gitignore
├── requirements.txt
├── research_diary.md
└── README.md
```

---

## 6. How to Reproduce (Windows PowerShell)

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt

python src/day1_load_mnist.py
python src/dataset.py
python src/baseline.py
python src/metrics.py
python src/run_sweep.py
python src/run_mitigation.py
python src/make_plots.py
```

*Note:* If `Activate.ps1` is blocked by PowerShell policy, run scripts directly with `.\venv\Scripts\python.exe <script>`.

---

## 7. Limitations & Planned Next Steps

- **Controlled Synthetic Benchmark:** Colored MNIST isolates shortcut learning cleanly, but real-world spurious correlations (e.g., backgrounds, hospital scanners, sensor artifacts) are noisier and harder to label explicitly.
- **CPU Subsample & Classic Models:** Experiments use `12,000` train / `5,000` test images with linear and tree-based scikit-learn models rather than CNNs/deep networks.
- **Next Stage (Jan–Mar 2027):** Literature review, citation verification, optional Phase 2 validation on a real-world bias dataset, and full IEEE-format paper draft (target: **March 20, 2027**).
