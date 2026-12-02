"""
data.py -- datasets for main.py, as numpy float32 arrays x (P, N0), y (P,), xt (Pt, N0), yt (Pt,).

mnist / fashion / cifar : two classes (--labels a b), smaller label -> -1, larger -> +1.  The P training and Pt
                test images are selected exactly as deepbays.tasks.{mnist,fashion_mnist,cifar}_dataset(N0, labels,
                dataSeed) does
                (np.random.RandomState(dataSeed).permutation of the images of the two classes, in dataset order)
                and normalized in the same way (global mean / std of the training subset), so a run sees the same
                data as the theory points computed with deepbays.  CIFAR: N0 = 3072 keeps the colour channels,
                N0 = 1024 converts to grayscale (torchvision weights .299 .587 .114).
                Fashion-MNIST classes: 0 T-shirt/top, 1 Trouser, 2 Pullover, 3 Dress, 4 Coat, 5 Sandal, 6 Shirt,
                7 Sneaker, 8 Bag, 9 Ankle boot.
single_index  : Gaussian inputs x ~ N(0, 1)^N0, teacher y = g(w* . x / sqrt(N0)) with |w*|^2 = N0 and
                g = teacherAct (erf, or relu with its prior mean 1/sqrt(2 pi) subtracted).  Same construction as
                deepbays.tasks.single_index_dataset (w* = N0^(1/2) * unit vector, dataSeed).
linear        : y = w* . x / sqrt(N0) (single_index with g = identity).
synthetic_1hl : deepbays.tasks.synthetic_1hl_dataset (random one-hidden-layer teacher with N1 units).
"""
import numpy as np


def _pm1(labels_arr, labels):
    """Class labels -> -1 (smaller class) / +1 (larger class)."""
    lo = min(labels)
    return np.where(labels_arr == lo, -1.0, 1.0).astype(np.float32)


def _filter(data, target, labels, n, dataSeed):
    """deepbays.tasks.classic_tasks.filter_by_label on in-memory tensors (dataset order, no shuffling)."""
    mask = np.zeros(len(target), dtype=bool)
    for lab in labels:
        mask |= target == lab
    data, target = data[mask], target[mask]
    rp = np.random.RandomState(dataSeed).permutation(len(target))
    return data[rp[:n]], target[rp[:n]]


def _torchvision_pair(task, N0, labels, P, Pt, dataSeed, dataDir):
    import torchvision
    if task in ("mnist", "fashion"):
        ds = torchvision.datasets.MNIST if task == "mnist" else torchvision.datasets.FashionMNIST
        tr = ds(root=dataDir, train=True, download=True)
        te = ds(root=dataDir, train=False, download=True)
        xtr = tr.data.numpy().astype(np.float32) / 255.0          # (60000, 28, 28), ToTensor scaling
        xte = te.data.numpy().astype(np.float32) / 255.0
        ytr, yte = tr.targets.numpy(), te.targets.numpy()
        if N0 != 28 * 28:
            raise ValueError(f"{task}: N0 must be 784")
    elif task == "cifar":
        tr = torchvision.datasets.CIFAR10(root=dataDir, train=True, download=True)
        te = torchvision.datasets.CIFAR10(root=dataDir, train=False, download=True)
        xtr = tr.data.astype(np.float32) / 255.0                   # (50000, 32, 32, 3)
        xte = te.data.astype(np.float32) / 255.0
        ytr, yte = np.array(tr.targets), np.array(te.targets)
        if N0 == 1024:                                             # grayscale, as deepbays.cifar_dataset
            w = np.array([0.299, 0.587, 0.114], dtype=np.float32)
            xtr, xte = xtr @ w, xte @ w
        elif N0 == 3072:                                           # colour, channel-first like ToTensor
            xtr, xte = xtr.transpose(0, 3, 1, 2), xte.transpose(0, 3, 1, 2)
        else:
            raise ValueError("cifar: N0 must be 3072 (colour) or 1024 (grayscale)")
    else:
        raise ValueError(task)
    x, y = _filter(xtr, ytr, labels, P, dataSeed)
    xt, yt = _filter(xte, yte, labels, Pt, dataSeed)
    x, xt = x.reshape(len(x), -1), xt.reshape(len(xt), -1)
    mean, std = x.mean(), x.std()                                  # deepbays normalizeDataset (training subset)
    x, xt = (x - mean) / std, (xt - mean) / std
    return x.astype(np.float32), _pm1(y, labels), xt.astype(np.float32), _pm1(yt, labels)


def _teacher(g):
    if g == "erf":
        from scipy.special import erf
        return erf
    if g == "relu":
        return lambda h: np.maximum(h, 0.0) - 1.0 / np.sqrt(2.0 * np.pi)
    if g == "linear":
        return lambda h: h
    if g == "tanh":
        return np.tanh
    raise ValueError(f"teacher activation {g}")


def _single_index(N0, P, Pt, dataSeed, teacherAct):
    rng = np.random.RandomState(dataSeed)
    w = rng.randn(N0)
    w /= np.linalg.norm(w)                                         # |w| = 1  <=>  w* = sqrt(N0) w, h = w*.x/sqrt(N0)
    g = _teacher(teacherAct)
    x = rng.randn(P, N0)
    y = g(x @ w)
    xt = rng.randn(Pt, N0)
    yt = g(xt @ w)
    return (x.astype(np.float32), y.astype(np.float32), xt.astype(np.float32), yt.astype(np.float32))


def make_data(task, N0, N1, act, P, Pt, labels=(4, 9), dataSeed=1234, dataDir="./data", teacherAct=None):
    task = str(task)
    if task in ("mnist", "fashion", "cifar"):
        return _torchvision_pair(task, N0, tuple(labels), P, Pt, dataSeed, dataDir)
    if task == "single_index":
        return _single_index(N0, P, Pt, dataSeed, teacherAct or act)
    if task == "linear":
        return _single_index(N0, P, Pt, dataSeed, "linear")
    if task == "synthetic_1hl":
        import deepbays as db
        d = db.tasks.synthetic_1hl_dataset(N0, N1, act, dataSeed)
        x, y, xt, yt = d.make_data(P, Pt)
        return (x.numpy().astype(np.float32), y.numpy().reshape(-1).astype(np.float32),
                xt.numpy().astype(np.float32), yt.numpy().reshape(-1).astype(np.float32))
    raise ValueError(f"unknown task {task}")


def task_name(task, labels):
    """Task part of the run name: mnist49, mnist01, fashion06, cifar01, single_index, ..."""
    if task in ("mnist", "fashion", "cifar"):
        a, b = sorted(int(l) for l in labels)
        return f"{task}{a}{b}"
    return task
