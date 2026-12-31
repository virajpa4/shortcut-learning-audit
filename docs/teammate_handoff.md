# Teammate Handoff Brief — Shortcut Learning Audit on Colored MNIST

**Last Updated:** December 31, 2026  
**Codebase Release:** `v1.0` (MIT License, Copyright 2026 Viraj Yogesh Patil)  
**Sprint Window:** January 4 – January 18, 2027 (Target: Official Peer-Reviewed Submission)

## 1. Project Overview (Plain English)

Imagine training a model to classify **Even digits (0, 2, 4, 6, 8)** vs. **Odd digits (1, 3, 5, 7, 9)**. If 99% of Even digits are painted **Red** and 99% of Odd digits are painted **Blue**, a lazy model ignores digit shape and memorizes a shortcut rule: *"Red = Even, Blue = Odd."* It appears accurate on matching tests, yet collapses on a Red `7` or Blue `2`.

This project audits:
- **Turning Point:** Across `50%`, `70%`, `80%`, `90%`, `95%`, and `99%` training color-label correlations, when do **Logistic Regression**, **Decision Tree**, and **Random Forest** shift from shape cues to color shortcuts?
- **Stress Testing:** How severely does performance drop across 4 paired test shifts on the same test digits?
- **Mitigation:** At severe bias (`95%` and `99%`), how do inverse group-frequency **Sample Weighting** and **Both-color Augmentation** compare on robustness and color reliance?

## 2. Evaluation Framework & Metrics

| Component | Definition | What It Measures |
| :--- | :--- | :--- |
| **ID (In-Distribution)** | Same color-label correlation as training | Apparent accuracy when the shortcut holds |
| **Randomized (50%)** | Red/Blue assigned randomly (50/50) | Performance when the shortcut cue is broken |
| **Reversed (0%)** | Opposite rule (Even → Blue, Odd → Red) | Collapse severity when color actively misleads |
| **Neutral `(0.5v, 0, 0.5v)`** | Purple control with matched brightness sum | Brightness-fair test removing the Red/Blue cue |
| **Worst-Group Accuracy (WGA)** | Lowest accuracy among the 4 `(label, color)` groups on Randomized test | Minority-group robustness (higher is better) |
| **Counterfactual Flip Rate (CFR)** | `%` of test digits whose prediction flips between All-Red and All-Blue | Direct color reliance (lower is better) |
| **Generalization Gap** | `Train Acc - ID Test Acc` (percentage points, `pp`) | Overfitting indicator |

## 3. Verified Data Sanity Checks & Grayscale Baseline (`v1.0`)

### Dataset Protocol (`src/dataset.py`)
- **Source:** Official MNIST (`60,000` train / `10,000` test, normalized to `0.0–1.0`).
- **Stratified Subsample (`seed=42`):** `12,000` train / `3,000` validation / `5,000` test, balanced across digits `0–9`, zero train/test overlap.
- **Label Task:** Binary parity (`0 = Even`, `1 = Odd`).
- **50% Correlation Check (`n=12,000`):** Even+Red `2,941` | Even+Blue `2,958` | Odd+Red `3,032` | Odd+Blue `3,069` (actual: `50.08%`).
- **99% Correlation Check (`n=12,000`):** Even+Red `5,847` | Even+Blue `52` | Odd+Red `81` | Odd+Blue `6,020` (actual: `98.89%`).
- **Neutral Brightness Check:** Total intensity sum ratio vs. Red/Blue = `1.00`.

### Shape-Only Grayscale Baseline (`results/baseline.csv`, `seed=42`)

| Model | Configuration | Train Acc | Val Acc | Test Acc | Gen Gap (`pp`) | Train Time |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | `max_iter=1000` | `90.92%` | `89.47%` | `89.26%` | `1.67` | `1.65s` |
| Decision Tree | `max_depth=16` | `98.95%` | `91.90%` | `92.40%` | `6.55` | `3.88s` |
| Random Forest | `n_estimators=100, max_depth=16` | `99.95%` | `95.97%` | `96.26%` | `3.69` | `2.43s` |

*Bias–Variance Diagnostic:* A shallower Decision Tree check produced `88.56%` train / `88.23%` val / `88.40%` test (`0.16 pp` gap, `1.46s`), showing underfitting compared with `max_depth=16` (`92.40%` test, `6.55 pp` gap).

## 4. Experiment Protocol & Expected Artifacts

- **Correlation Sweep (`src/run_sweep.py`):** `6` correlations (`50, 70, 80, 90, 95, 99%`) × `3` seeds (`0, 1, 2`) × `3` models = **`54` fits**. Train color seed = `100 + seed`; eval color seed = `500 + seed * 10` (`+1` ID, `+2` Randomized, `+3` Reversed).
  - Outputs: `results/sweep_raw.csv` (`54` rows), `results/sweep_summary.csv` (`18` rows, Mean ± SD).
- **Mitigation Comparison (`src/run_mitigation.py`):** `95%` and `99%` × `3` seeds × `3` models × `3` methods = **`54` fits**.
  1. `No Fix Baseline` (standard biased training)
  2. `Sample Weighting` (`w_g = N / (K * n_g)`)
  3. `Both-color Augmentation` (`24,000` shuffled Red/Blue pairs, `seed = 300 + seed`)
  - Outputs: `results/mitigation_raw.csv` (`54` rows), `results/mitigation_summary.csv` (`18` rows, Mean ± SD). Training accuracy is evaluated on original biased `X_tr_rgb` for fair comparison.
- **Sanity Verification Before Writing:** Confirm `baseline.csv` has `3` rows (`DT Test = 92.40%`), both summary CSVs have `18` rows each with zero `NaN` values, and `No Fix` rows in `mitigation_summary.csv` match the `95%` / `99%` rows in `sweep_summary.csv` with `0.0` diff.
- **Generated Figures (`results/figures/`):**
  - `sample_digits.png`
  - `fig1_sweep_accuracy.png`
  - `fig2_sweep_wga_cfr.png`
  - `fig3_group_heatmap_99.png`
  - `fig4_mitigation_wga_cfr.png`
  - `fig5_mitigation_shift_acc.png`
  - `fig6_error_analysis_grid.png` (Random Forest, `99%`, `seed=0`)

*Exact sweep and mitigation summary numbers are read directly from the generated CSV files in `results/` (and shared internally via the team workspace); do not use estimated values.*

## 5. 3-Member Team Roles & Sprint Timeline (Jan 4 – Jan 18, 2027)

| Member | Role | Core Deliverables | Key Deadlines |
| :--- | :--- | :--- | :--- |
| **Viraj Yogesh Patil** (`virajpa4`, ORCID: `0009-0007-3018-9413`) | First Author, Corresponding Author & Project Lead (RCPIT / RCPCOEP, DBATU, Shirpur) | Stage `3` CSVs + `7` PNGs; write Sec 3–6 & CRediT statement; retain repo/Overleaf/Final folder ownership; approve venue; run numerical & similarity audit; official portal submission | Assets Jan 4; Draft Jan 8–10; Verify Jan 13–15; Submit Jan 18 |
| **M. Koushali** | Literature Review, Related Work & Venue Shortlist Lead (SPMVV, Tirupati, AP) | Shortlist `2–3` verified official IEEE/Springer/ACM/Scopus/DBLP venues; open & verify `5–7` genuine peer-reviewed/arXiv papers; draft Sec 2 (Related Work) | Venues Jan 5; 3 papers Jan 6; 5–7 rows Jan 9; Sec 2 Jan 11 |
| **Member 3** (TBD Full Legal Name) | Front Matter, LaTeX/Typesetting, BibTeX & QA Lead | Set up `4–6` page IEEE 2-column / LNCS template; draft Abstract & Sec 1; compile clean IEEE `.bib` from verified rows only; integrate `3–4` figures & Tables I–III; Mock/Final PDF & double-blind QA | Template Jan 6; Abstract/Intro Jan 8–9; BibTeX & Mock PDF Jan 12; QA & Final PDF Jan 14–15 |

## 6. Ground Rules & Scope Boundaries

- **Authorship:** First & Corresponding Author is locked to Viraj Yogesh Patil. Co-author order (2nd–3rd) is locked on **January 12, 2027** based on documented tasks completed; incomplete contributions move to Acknowledgements.
- **Scope Freeze (`v1.0`):** No new CNN/ResNet architectures or Phase 2 sweeps during Jan 4–18. Paper covers CPU-reproducible classical `scikit-learn` experiments on synthetic Colored MNIST.
- **Repository Access:** Repo remains under `virajpa4` (MIT License) with no direct push rights for collaborators.
- **Venue Safety:** Official peer-reviewed portals only (Microsoft CMT, EasyChair, OpenReview, EDAS). Primary submission must be free (registration fees only post-acceptance). No predatory fast-publish journals.
- **Confidentiality & Double-Blind Check:** No early public posting of draft PDFs/preprints before January 18 sign-off. Strip author names, institutions, emails, ORCID, and identifying GitHub URLs from anonymous review PDFs if required by the venue.

## 7. Quick Limitations (For Honest Paper Framing)

- Synthetic benchmark isolating color bias (real-world biases are noisier and often unlabeled).
- Stratified subsample (`12k` train / `5k` test) with classical linear/tree models rather than deep CNNs/ViTs.
- Both mitigation methods assume known spurious-group labels (`color`).