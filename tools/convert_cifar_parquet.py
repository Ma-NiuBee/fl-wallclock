"""Rebuild torchvision-format CIFAR-10 batches from the hf-mirror parquet files.

Why: cs.toronto.edu (torchvision's default source) is unreachable/very slow here
(~5 KB/s). hf-mirror.com hosts uoft-cs/cifar10 (plain_text config: img PNG bytes
+ label), which we convert back into the official cifar-10-batches-py layout so
`torchvision.datasets.CIFAR10(data_dir, download=False)` loads it unchanged.

Usage: python tools/convert_cifar_parquet.py [data_dir]
"""
import io
import os
import pickle
import sys

import numpy as np
import pyarrow.parquet as pq
from PIL import Image


def load_split(parquet_path):
    t = pq.read_table(parquet_path, columns=["img", "label"])
    imgs = t.column("img").to_pylist()
    labels = np.asarray(t.column("label").to_numpy(zero_copy_only=False), dtype=np.int64)
    data = np.empty((len(imgs), 3072), dtype=np.uint8)
    for i, rec in enumerate(imgs):
        im = Image.open(io.BytesIO(rec["bytes"])).convert("RGB")
        if im.size != (32, 32):
            raise ValueError(f"unexpected image size {im.size} at row {i}")
        data[i] = np.asarray(im, dtype=np.uint8).reshape(-1)
    return data, labels


def dump(path, batch_label, data, labels):
    with open(path, "wb") as f:
        pickle.dump({"batch_label": batch_label,
                     "labels": labels.tolist(),
                     "data": data,
                     "filenames": [f"{batch_label}_{i:05d}.png" for i in range(len(labels))]},
                    f, protocol=4)


def main():
    data_dir = sys.argv[1] if len(sys.argv) > 1 else "data"
    src = os.path.join(data_dir, "_cifar_src")
    out = os.path.join(data_dir, "cifar-10-batches-py")
    os.makedirs(out, exist_ok=True)

    tr_data, tr_labels = load_split(os.path.join(src, "train-00000-of-00001.parquet"))
    te_data, te_labels = load_split(os.path.join(src, "test-00000-of-00001.parquet"))
    assert tr_data.shape == (50000, 3072) and te_data.shape == (10000, 3072)
    for start in range(0, 50000, 10000):
        k = start // 10000 + 1
        dump(os.path.join(out, f"data_batch_{k}"), f"training batch {k} of 5",
             tr_data[start:start + 10000], tr_labels[start:start + 10000])
    dump(os.path.join(out, "test_batch"), "testing batch 1 of 1", te_data, te_labels)
    # torchvision expects batches.meta with the 10 label names
    with open(os.path.join(out, "batches.meta"), "wb") as f:
        pickle.dump({"num_cases_per_batch": 10000,
                     "label_names": ["airplane", "automobile", "bird", "cat", "deer",
                                     "dog", "frog", "horse", "ship", "truck"],
                     "num_vis": 3072}, f, protocol=4)
    print("written", out)
    print("train class counts", np.bincount(tr_labels).tolist())
    print("test  class counts", np.bincount(te_labels).tolist())
    print("train mean/std", float(tr_data.mean() / 255), float(tr_data.std() / 255))


if __name__ == "__main__":
    main()
