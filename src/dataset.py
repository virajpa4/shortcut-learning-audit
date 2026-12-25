from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split


def load_mnist_splits(
    npz_path="data/mnist.npz",
    n_train=12000,
    n_val=3000,
    n_test=5000,
    seed=42,
):
    path = Path(npz_path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} nahi sapadli! Aadhi 'python src/day1_load_mnist.py' run kar."
        )

    with np.load(path) as data:
        X_train_full = data["x_train"].astype(np.float32) / 255.0
        y_train_full = data["y_train"].astype(np.int64)
        X_test_full = data["x_test"].astype(np.float32) / 255.0
        y_test_full = data["y_test"].astype(np.int64)

    # Official train (60,000) madhun Train + Val kadh (test la touch nahi)
    X_train, X_temp, y_tr_dig, y_temp_dig = train_test_split(
        X_train_full,
        y_train_full,
        train_size=n_train,
        stratify=y_train_full,
        random_state=seed,
    )
    if n_val < len(X_temp):
        X_val, _, y_val_dig, _ = train_test_split(
            X_temp,
            y_temp_dig,
            train_size=n_val,
            stratify=y_temp_dig,
            random_state=seed,
        )
    else:
        X_val, y_val_dig = X_temp, y_temp_dig

    # Official test (10,000) madhun stratified Test subsample
    if n_test < len(X_test_full):
        X_test, _, y_te_dig, _ = train_test_split(
            X_test_full,
            y_test_full,
            train_size=n_test,
            stratify=y_test_full,
            random_state=seed,
        )
    else:
        X_test, y_te_dig = X_test_full, y_test_full

    return (
        (X_train, y_tr_dig % 2, y_tr_dig),
        (X_val, y_val_dig % 2, y_val_dig),
        (X_test, y_te_dig % 2, y_te_dig),
    )


def colorize_red_blue(X_gray, y_binary, corr=0.99, seed=42):
    rng = np.random.default_rng(seed)
    n = len(X_gray)

    # Aligned rule: Even(0) -> Red(0), Odd(1) -> Blue(1)
    is_aligned = rng.random(n) < corr
    colors = np.where(is_aligned, y_binary, 1 - y_binary).astype(np.int64)

    X_rgb = np.zeros((n, 28, 28, 3), dtype=np.float32)
    red_mask = colors == 0
    blue_mask = colors == 1

    X_rgb[red_mask, :, :, 0] = X_gray[red_mask]    # Red: (v, 0, 0)
    X_rgb[blue_mask, :, :, 2] = X_gray[blue_mask]  # Blue: (0, 0, v)
    return X_rgb, colors


def colorize_neutral(X_gray):
    X_rgb = np.zeros((len(X_gray), 28, 28, 3), dtype=np.float32)
    X_rgb[:, :, :, 0] = 0.5 * X_gray  # Neutral: (0.5v, 0, 0.5v)
    X_rgb[:, :, :, 2] = 0.5 * X_gray
    return X_rgb


def print_group_counts(title, y_binary, colors):
    even_red = np.sum((y_binary == 0) & (colors == 0))
    even_blue = np.sum((y_binary == 0) & (colors == 1))
    odd_red = np.sum((y_binary == 1) & (colors == 0))
    odd_blue = np.sum((y_binary == 1) & (colors == 1))
    actual_corr = np.mean(colors == y_binary) * 100

    print(f"\n--- {title} (n={len(y_binary)}) ---")
    print(f"Even + Red  : {even_red}")
    print(f"Even + Blue : {even_blue}")
    print(f"Odd  + Red  : {odd_red}")
    print(f"Odd  + Blue : {odd_blue}")
    print(f"Actual correlation: {actual_corr:.2f}%")


def save_sample_plot(X_50, c_50, X_99, c_99, X_neut, y_bin, y_dig, save_path):
    even_idx = np.where(y_bin == 0)[0][:5]
    odd_idx = np.where(y_bin == 1)[0][:5]
    idx = np.concatenate([even_idx, odd_idx])

    rows = [
        ("50% Corr\n(Random)", X_50, c_50),
        ("99% Corr\n(Shortcut)", X_99, c_99),
        ("Neutral\n(0.5v,0,0.5v)", X_neut, None),
    ]

    fig, axes = plt.subplots(3, len(idx), figsize=(15, 5.2))
    for r, (row_label, imgs, cols) in enumerate(rows):
        for c, sample_i in enumerate(idx):
            ax = axes[r, c]
            ax.imshow(imgs[sample_i])
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)

            if r == 0:
                parity = "E" if y_bin[sample_i] == 0 else "O"
                ax.set_title(f"{y_dig[sample_i]} ({parity})", fontsize=10)
            if c == 0:
                ax.set_ylabel(row_label, fontsize=10, fontweight="bold")

            if cols is not None:
                cname = "Red" if cols[sample_i] == 0 else "Blue"
                ax.set_xlabel(cname, fontsize=8)
            else:
                ax.set_xlabel("Neutral", fontsize=8)

    fig.suptitle(
        "Colored MNIST Samples: 50% vs 99% Correlation vs Neutral Control",
        fontsize=13,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])

    out_path = Path(save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"\nSaved sample plot to: {out_path}")


if __name__ == "__main__":
    (X_tr, y_tr_b, y_tr_d), (X_val, y_val_b, y_val_d), (X_te, y_te_b, y_te_d) = (
        load_mnist_splits()
    )
    print(f"Splits -> Train: {X_tr.shape} | Val: {X_val.shape} | Test: {X_te.shape}")

    X_tr_50, c_tr_50 = colorize_red_blue(X_tr, y_tr_b, corr=0.50, seed=42)
    X_tr_99, c_tr_99 = colorize_red_blue(X_tr, y_tr_b, corr=0.99, seed=42)
    X_tr_neut = colorize_neutral(X_tr)

    print_group_counts("Train 50% Corr (No Shortcut)", y_tr_b, c_tr_50)
    print_group_counts("Train 99% Corr (Strong Shortcut)", y_tr_b, c_tr_99)

    save_sample_plot(
        X_tr_50, c_tr_50, X_tr_99, c_tr_99, X_tr_neut, y_tr_b, y_tr_d,
        "results/figures/sample_digits.png",
    )
    ratio = X_tr_neut.sum(axis=-1).mean() / X_tr.mean()
    print(f"Neutral brightness sum ratio (expected 1.00): {ratio:.2f}")