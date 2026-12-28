"""Datasets + Dirichlet (label-skew) client partitioning."""
import os

import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision import datasets, transforms


class SyntheticVision(Dataset):
    """Class-conditional Gaussian blobs shaped like images; no download needed."""

    def __init__(self, n, kind="mlp", num_classes=10, seed=0):
        g = torch.Generator().manual_seed(seed)
        shape = (1, 28, 28) if kind == "mlp" else (3, 32, 32)
        means = torch.randn(num_classes, *shape, generator=g)
        y = torch.randint(0, num_classes, (n,), generator=g)
        x = means[y] + 0.8 * torch.randn(n, *shape, generator=g)
        self.data = x
        self.targets = y.tolist()

    def __len__(self):
        return self.data.shape[0]

    def __getitem__(self, i):
        return self.data[i], self.targets[i]


def load_datasets(dataset, data_dir, synthetic_n=2000, synthetic_test=400):
    """Return (train_ds, test_ds, model_kind). FEMNIST via torchvision EMNIST is a TODO."""
    if dataset == "mnist":
        tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
        tr = datasets.MNIST(data_dir, train=True, download=True, transform=tf)
        te = datasets.MNIST(data_dir, train=False, download=True, transform=tf)
        return tr, te, "mlp"
    if dataset == "fmnist":
        tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.2860,), (0.3530,))])
        tr = datasets.FashionMNIST(data_dir, train=True, download=True, transform=tf)
        te = datasets.FashionMNIST(data_dir, train=False, download=True, transform=tf)
        return tr, te, "mlp"
    if dataset == "cifar10":
        tf = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
        ])
        # The official source (cs.toronto.edu) is unreachable/very slow from this
        # machine, so data/cifar-10-batches-py was rebuilt from the hf-mirror copy
        # of uoft-cs/cifar10 (tools/convert_cifar_parquet.py). Those files hold the
        # same images/labels but not the official tarball's md5, so when the local
        # batch directory exists we check file presence instead of md5.
        local_batches = os.path.join(data_dir, "cifar-10-batches-py")
        if os.path.isdir(local_batches):
            import pickle

            class _LocalCIFAR10(datasets.CIFAR10):
                def _check_integrity(self):
                    return all(
                        os.path.isfile(os.path.join(self.root, self.base_folder, fn))
                        for fn, _ in self.train_list + self.test_list
                    )

                def _load_meta(self):
                    # same as torchvision's, minus the md5 check on batches.meta
                    path = os.path.join(self.root, self.base_folder, self.meta["filename"])
                    with open(path, "rb") as infile:
                        data = pickle.load(infile, encoding="latin1")
                    self.classes = data[self.meta["key"]]
                    self.class_to_idx = {_class: i for i, _class in enumerate(self.classes)}

            tr = _LocalCIFAR10(data_dir, train=True, download=False, transform=tf)
            te = _LocalCIFAR10(data_dir, train=False, download=False, transform=tf)
        else:
            tr = datasets.CIFAR10(data_dir, train=True, download=True, transform=tf)
            te = datasets.CIFAR10(data_dir, train=False, download=True, transform=tf)
        return tr, te, "cnn"
    if dataset == "synthetic":
        return (SyntheticVision(synthetic_n, "mlp", seed=0),
                SyntheticVision(synthetic_test, "mlp", seed=999), "mlp")
    raise ValueError(f"unknown dataset: {dataset}")


def dirichlet_partition(labels, num_clients, alpha, seed):
    """Label-skew partition: per class, draw Dirichlet(alpha) proportions over clients."""
    labels = np.asarray(labels)
    rng = np.random.default_rng(seed)
    num_classes = int(labels.max()) + 1
    client_lists = [[] for _ in range(num_clients)]
    for c in range(num_classes):
        idx = np.where(labels == c)[0]
        rng.shuffle(idx)
        if len(idx) == 0:
            continue
        props = rng.dirichlet(np.full(num_clients, alpha)) * len(idx)
        counts = np.floor(props).astype(int)
        rem = len(idx) - counts.sum()
        if rem > 0:
            order = np.argsort(-(props - counts))
            counts[order[:rem]] += 1
        start = 0
        for i in range(num_clients):
            if counts[i] > 0:
                client_lists[i].extend(idx[start:start + counts[i]].tolist())
                start += counts[i]
    return [np.array(sorted(l), dtype=np.int64) for l in client_lists]


def build_client_indices(train_ds, num_clients, alpha, seed):
    labels = train_ds.targets if hasattr(train_ds, "targets") else [y for _, y in train_ds]
    return dirichlet_partition(labels, num_clients, alpha, seed)
