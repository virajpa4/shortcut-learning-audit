import numpy as np
from sklearn.metrics import accuracy_score

from dataset import colorize_red_blue, colorize_neutral


def flatten_images(X):
    return X.reshape(len(X), -1)


def colorize_all_single(X_gray, color):
    # color: 0 = all Red (v, 0, 0), 1 = all Blue (0, 0, v)
    X_rgb = np.zeros((len(X_gray), 28, 28, 3), dtype=np.float32)
    channel = 0 if color == 0 else 2
    X_rgb[:, :, :, channel] = X_gray
    return X_rgb


def make_test_sets(X_test_gray, y_test_bin, train_corr, seed=42):
    X_id, c_id = colorize_red_blue(
        X_test_gray, y_test_bin, corr=train_corr, seed=seed + 1
    )
    X_rand, c_rand = colorize_red_blue(
        X_test_gray, y_test_bin, corr=0.50, seed=seed + 2
    )
    X_rev, c_rev = colorize_red_blue(
        X_test_gray, y_test_bin, corr=0.00, seed=seed + 3
    )
    X_neut = colorize_neutral(X_test_gray)

    return {
        "ID": (X_id, c_id),
        "Randomized": (X_rand, c_rand),
        "Reversed": (X_rev, c_rev),
        "Neutral": (X_neut, None),
    }


def compute_group_accuracies(y_true, y_pred, colors):
    groups = [
        (0, 0, "Even+Red"),
        (0, 1, "Even+Blue"),
        (1, 0, "Odd+Red"),
        (1, 1, "Odd+Blue"),
    ]
    accs = {}
    for label, color, name in groups:
        mask = (y_true == label) & (colors == color)
        if np.sum(mask) > 0:
            accs[name] = float(np.mean(y_pred[mask] == y_true[mask]) * 100.0)
    return accs


def compute_wga(y_true, y_pred, colors):
    group_accs = compute_group_accuracies(y_true, y_pred, colors)
    worst_group = min(group_accs, key=group_accs.get)
    return group_accs[worst_group], worst_group, group_accs


def compute_cfr(model, X_gray):
    X_all_red = colorize_all_single(X_gray, color=0)
    X_all_blue = colorize_all_single(X_gray, color=1)

    pred_red = model.predict(flatten_images(X_all_red))
    pred_blue = model.predict(flatten_images(X_all_blue))
    return float(np.mean(pred_red != pred_blue) * 100.0)


def compute_gen_gap(train_acc_pct, test_acc_pct):
    return float(train_acc_pct - test_acc_pct)


def evaluate_model(
    model,
    X_train_rgb,
    y_train_bin,
    X_test_gray,
    y_test_bin,
    train_corr,
    seed=42,
):
    train_pred = model.predict(flatten_images(X_train_rgb))
    train_acc = float(accuracy_score(y_train_bin, train_pred) * 100.0)

    test_sets = make_test_sets(
        X_test_gray, y_test_bin, train_corr=train_corr, seed=seed
    )
    test_accs = {}
    rand_pred, rand_colors = None, None

    for set_name, (X_t, c_t) in test_sets.items():
        preds = model.predict(flatten_images(X_t))
        test_accs[set_name] = float(accuracy_score(y_test_bin, preds) * 100.0)
        if set_name == "Randomized":
            rand_pred = preds
            rand_colors = c_t

    wga_rand, worst_group, group_accs = compute_wga(
        y_test_bin, rand_pred, rand_colors
    )
    cfr_pct = compute_cfr(model, X_test_gray)
    gen_gap_id = compute_gen_gap(train_acc, test_accs["ID"])
    shift_drop_rev = float(test_accs["ID"] - test_accs["Reversed"])

    return {
        "train_acc_pct": round(train_acc, 2),
        "id_acc_pct": round(test_accs["ID"], 2),
        "rand_acc_pct": round(test_accs["Randomized"], 2),
        "rev_acc_pct": round(test_accs["Reversed"], 2),
        "neutral_acc_pct": round(test_accs["Neutral"], 2),
        "gen_gap_id_pp": round(gen_gap_id, 2),
        "shift_drop_rev_pp": round(shift_drop_rev, 2),
        "wga_rand_pct": round(wga_rand, 2),
        "worst_group": worst_group,
        "cfr_pct": round(cfr_pct, 2),
        "even_red_acc_pct": round(group_accs.get("Even+Red", float("nan")), 2),
        "even_blue_acc_pct": round(group_accs.get("Even+Blue", float("nan")), 2),
        "odd_red_acc_pct": round(group_accs.get("Odd+Red", float("nan")), 2),
        "odd_blue_acc_pct": round(group_accs.get("Odd+Blue", float("nan")), 2),
    }


if __name__ == "__main__":
    # Hand-verifiable sanity check (tiny dummy models + 40 synthetic images)
    class AlwaysFollowColorModel:
        def predict(self, X_flat):
            X_rgb = X_flat.reshape(-1, 28, 28, 3)
            red_sum = X_rgb[:, :, :, 0].sum(axis=(1, 2))
            blue_sum = X_rgb[:, :, :, 2].sum(axis=(1, 2))
            return (blue_sum > red_sum).astype(np.int64)

    class ConstantEvenModel:
        def predict(self, X_flat):
            return np.zeros(len(X_flat), dtype=np.int64)

    # 1. Exact 10-row manual check for compute_wga()
    y_10 = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
    c_10 = np.array([0, 0, 0, 1, 1, 1, 1, 1, 0, 0])  # Red=0, Blue=1
    pred_10 = c_10.copy()  # Shortcut rule: Red->0, Blue->1
    wga_10, wg_10, gaccs_10 = compute_wga(y_10, pred_10, c_10)
    print("Manual 10-row group accs:", gaccs_10)
    print(f"Manual 10-row WGA: {wga_10:.1f}% ({wg_10})")
    assert wga_10 == 0.0 and gaccs_10["Even+Red"] == 100.0

    # 2. Full evaluate_model() check on 40 synthetic white squares
    X_dummy = np.ones((40, 28, 28), dtype=np.float32)
    y_dummy = np.array([0] * 20 + [1] * 20, dtype=np.int64)
    X_tr_dummy, _ = colorize_red_blue(X_dummy, y_dummy, corr=0.99, seed=7)

    res_color = evaluate_model(
        AlwaysFollowColorModel(), X_tr_dummy, y_dummy, X_dummy, y_dummy, 0.99, seed=7
    )
    res_const = evaluate_model(
        ConstantEvenModel(), X_tr_dummy, y_dummy, X_dummy, y_dummy, 0.99, seed=7
    )

    print("\nAlwaysFollowColorModel (pure shortcut):", res_color)
    print("ConstantEvenModel (ignores color)     :", res_const)

    assert res_color["rev_acc_pct"] == 0.0
    assert res_color["wga_rand_pct"] == 0.0
    assert res_color["cfr_pct"] == 100.0
    assert res_const["cfr_pct"] == 0.0
    assert res_const["rand_acc_pct"] == 50.0
    assert res_const["rev_acc_pct"] == 50.0
    assert res_const["neutral_acc_pct"] == 50.0
    print("\nAll metrics sanity checks PASSED!")