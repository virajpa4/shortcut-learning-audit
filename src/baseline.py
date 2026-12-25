from pathlib import Path
import time
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

from dataset import load_mnist_splits


def flatten_images(X):
    return X.reshape(len(X), -1)


def get_models(seed=42):
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=seed),
        "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=seed),
        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            max_depth=16,
            n_jobs=-1,
            random_state=seed,
        ),
    }


def main():
    (X_tr, y_tr, _), (X_val, y_val, _), (X_te, y_te, _) = load_mnist_splits()

    X_tr_flat = flatten_images(X_tr)
    X_val_flat = flatten_images(X_val)
    X_te_flat = flatten_images(X_te)
    print(
        f"Flattened shapes -> Train: {X_tr_flat.shape} "
        f"| Val: {X_val_flat.shape} | Test: {X_te_flat.shape}\n"
    )

    rows = []
    for name, model in get_models(seed=42).items():
        start = time.perf_counter()
        model.fit(X_tr_flat, y_tr)
        elapsed = time.perf_counter() - start

        train_acc = accuracy_score(y_tr, model.predict(X_tr_flat)) * 100
        val_acc = accuracy_score(y_val, model.predict(X_val_flat)) * 100
        test_acc = accuracy_score(y_te, model.predict(X_te_flat)) * 100
        gen_gap = train_acc - test_acc

        rows.append({
            "model": name,
            "train_acc_pct": round(train_acc, 2),
            "val_acc_pct": round(val_acc, 2),
            "test_acc_pct": round(test_acc, 2),
            "gen_gap_pp": round(gen_gap, 2),
            "train_time_sec": round(elapsed, 2),
        })
        print(
            f"{name:20s} | Train: {train_acc:6.2f}% | Val: {val_acc:6.2f}% "
            f"| Test: {test_acc:6.2f}% | Gap: {gen_gap:5.2f} pp | Time: {elapsed:.2f}s"
        )

    df = pd.DataFrame(rows)
    out_path = Path("results/baseline.csv")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"\nSaved baseline results to: {out_path}")


if __name__ == "__main__":
    main()