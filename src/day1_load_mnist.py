from pathlib import Path
import urllib.request
import numpy as np

data_dir = Path("data")
data_dir.mkdir(exist_ok=True)

npz_path = data_dir / "mnist.npz"
url = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"

if not npz_path.exists():
    tmp_path = data_dir / "mnist.npz.tmp"
    print("Downloading mnist.npz...")
    urllib.request.urlretrieve(url, tmp_path)
    tmp_path.replace(npz_path)

print("Loading MNIST...")
with np.load(npz_path) as data:
    X_train, y_train = data["x_train"], data["y_train"]
    X_test, y_test = data["x_test"], data["y_test"]

# Official 60,000 train + 10,000 test -> (70000, 784) normalized 0.0..1.0
X = np.concatenate([X_train, X_test], axis=0).reshape(-1, 784).astype(np.float32) / 255.0
y_digit = np.concatenate([y_train, y_test], axis=0).astype(np.int64)
y_binary = y_digit % 2  # 0 = Even, 1 = Odd

print("X shape:", X.shape, "| dtype:", X.dtype)
print("Pixel range:", X.min(), "to", X.max())
print("First 10 original digits:", y_digit[:10])
print("First 10 Even/Odd labels:", y_binary[:10])

labels, counts = np.unique(y_binary, return_counts=True)
for label, count in zip(labels, counts):
    name = "Even" if label == 0 else "Odd"
    print(f"Class {label} ({name}): {count} images")