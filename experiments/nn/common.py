"""Shared pieces for the NN release-gate study: data, models, float64 reference,
boundary probes, seeded faults."""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

REPO = Path(__file__).resolve().parents[2]
DESKTOP = REPO.parent
sys.path.insert(0, str(REPO / "research" / "code"))

LADDER = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1]


# ---------------------------------------------------------------- data

def load_dataset(name, seed=0, train_rows=400_000):
    """float32 x_train, y_train, x_test, y_test, feature names. Same cleaning as serving."""
    from edgeids.datasets import binary_labels, choose_features, matrix, read_table
    if name == "cicids2017":
        import pandas as pd
        feats = json.loads((REPO / "artifacts" / "feature_columns.json").read_text())
        d = DESKTOP / "Thesis_IDS" / "data"
        tr = pd.read_parquet(d / "train_data.parquet", columns=feats + ["label_binary"])
        te = pd.read_parquet(d / "test_data.parquet", columns=feats + ["label_binary"])
        xtr, ytr = matrix(tr, feats), tr["label_binary"].to_numpy().astype(np.int64)
        xte, yte = matrix(te, feats), te["label_binary"].to_numpy().astype(np.int64)
    elif name == "unsw_nb15":
        d = DESKTOP / "datasets" / "unsw_nb15"
        tr = read_table(str(d / "UNSW_NB15_training-set.csv"))
        te = read_table(str(d / "UNSW_NB15_testing-set.csv"))
        feats, _ = choose_features(tr, "label", [], [])
        benign = ["benign", "normal", "0"]
        xtr, ytr = matrix(tr, feats), binary_labels(tr["label"], benign)
        xte, yte = matrix(te, feats), binary_labels(te["label"], benign)
    elif name == "ton_iot":
        from sklearn.model_selection import train_test_split
        df = read_table(str(DESKTOP / "datasets" / "ton_iot" / "Train_Test_Network_dataset" / "train_test_network.csv"))
        feats, _ = choose_features(df, "label", [], [])
        x, y = matrix(df, feats), binary_labels(df["label"], ["benign", "normal", "0"])
        xtr, xte, ytr, yte = train_test_split(x, y, test_size=0.3, stratify=y, random_state=0)
    else:
        raise ValueError(name)
    if len(xtr) > train_rows:
        idx = np.random.default_rng(seed).choice(len(xtr), train_rows, replace=False)
        xtr, ytr = xtr[idx], ytr[idx]
    return xtr, ytr, xte, yte, list(feats)


# ---------------------------------------------------------------- model

class Net(nn.Module):
    """Scaler folded in; optional fault hooks that export as plain ONNX ops."""

    def __init__(self, arch, n_feat, mean, scale):
        super().__init__()
        self.arch = arch
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32))
        self.register_buffer("scale", torch.tensor(scale, dtype=torch.float32))
        if arch == "mlp":
            self.l1, self.l2 = nn.Linear(n_feat, 64), nn.Linear(64, 32)
            self.head = nn.Linear(32, 1)
        elif arch == "cnn":
            self.l1 = nn.Conv1d(1, 16, 3, padding=1)
            self.l2 = nn.Conv1d(16, 32, 3, padding=1)
            self.head = nn.Sequential(nn.Flatten(), nn.Linear(32 * n_feat, 32), nn.ReLU(), nn.Linear(32, 1))
        else:
            raise ValueError(arch)
        # fault hooks (None = off)
        self.perm = self.clamp = self.mask = self.shift = self.clip1 = None

    def hidden(self, x):
        if self.perm is not None:
            x = x[:, self.perm]
        if self.clamp is not None:
            x = torch.minimum(x, self.clamp)
        if self.mask is not None:
            x = x * self.mask
        if self.shift is not None:
            x = x + self.shift
        h = (x - self.mean) / self.scale
        if self.arch == "cnn":
            h = h.unsqueeze(1)
        a1 = torch.relu(self.l1(h))
        if self.clip1 is not None:
            a1 = torch.minimum(a1, self.clip1)
        a2 = torch.relu(self.l2(a1))
        return a1, a2

    def forward(self, x):
        return self.head(self.hidden(x)[1])


def train(arch, xtr, ytr, seed, epochs=5, batch=2048):
    torch.manual_seed(seed)
    mean = xtr.astype(np.float64).mean(0)
    scale = xtr.astype(np.float64).std(0)
    scale[scale == 0] = 1.0
    net = Net(arch, xtr.shape[1], mean, scale)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    lossf = nn.BCEWithLogitsLoss()
    x, y = torch.from_numpy(xtr), torch.from_numpy(ytr.astype(np.float32))
    g = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        for idx in torch.randperm(len(x), generator=g).split(batch):
            opt.zero_grad()
            lossf(net(x[idx])[:, 0], y[idx]).backward()
            opt.step()
    return net.eval()


def export(net, path, n_feat):
    net = net.float().eval()
    torch.onnx.export(net, (torch.zeros(4, n_feat),), str(path), input_names=["x"], output_names=["logit"],
                      dynamic_axes={"x": {0: "N"}, "logit": {0: "N"}}, opset_version=17, dynamo=False)


@torch.no_grad()
def ref64(net, x, batch=65536):
    """Reference logits: same float32 weights and inputs, evaluated in float64."""
    m = _double(net)
    return np.concatenate([m(torch.from_numpy(np.asarray(x[i:i + batch], dtype=np.float64)))[:, 0].numpy()
                           for i in range(0, len(x), batch)])


def _double(net):
    import copy
    return copy.deepcopy(net).double()


# ---------------------------------------------------------------- probes

@torch.no_grad()
def make_probes(net, n_pairs=2000, seed=1):
    """Data-free boundary probes from the model alone (scaler + weights)."""
    m = _double(net)
    f = lambda a: m(torch.from_numpy(a))[:, 0].numpy()  # noqa: E731
    mean, scale = m.mean.numpy(), m.scale.numpy()
    rng = np.random.default_rng(seed)
    pts = np.maximum(mean + scale * rng.standard_normal((20 * n_pairs, len(mean))), 0.0)
    v = f(pts)
    neg, pos = pts[v < -LADDER[-1]], pts[v > LADDER[-1]]
    k = min(n_pairs, len(neg), len(pos))
    if k == 0:
        raise RuntimeError(f"no boundary pairs: {len(neg)} neg, {len(pos)} pos")
    a = neg[rng.choice(len(neg), k, replace=len(neg) < k)]
    b = pos[rng.choice(len(pos), k, replace=len(pos) < k)]
    xs, tgt, pair = [], [], []
    for lvl in LADDER:
        for sign in (-1, 1):
            t = sign * lvl
            lo, hi = np.zeros(k), np.ones(k)
            for _ in range(80):
                mid = (lo + hi) / 2
                below = f(a + mid[:, None] * (b - a)) < t
                lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
            xs.append(a + ((lo + hi) / 2)[:, None] * (b - a))
            tgt.append(np.full(k, t)); pair.append(np.arange(k))
    x32 = np.concatenate(xs).astype(np.float32)
    return x32, np.concatenate(tgt), np.concatenate(pair), {"pairs": int(k), "neg": int(len(neg)), "pos": int(len(pos))}


# ---------------------------------------------------------------- faults

@torch.no_grad()
def make_faults(net, xte, feats):
    """Seeded deployment faults: name -> (faulty Net, description). Chosen from test statistics."""
    import copy
    xt = torch.from_numpy(xte[:200_000])
    a1, a2 = net.hidden(xt)
    dims1 = (0, 2) if net.arch == "cnn" else (0,)
    r1, r2 = (a1 > 0).float().mean(dims1).numpy(), (a2 > 0).float().mean(dims1).numpy()
    live1, live2 = np.where(r1 > 0)[0], np.where(r2 > 0)[0]
    rare1 = int(live1[np.argmin(r1[live1])]); common1 = int(np.argmax(r1))
    rare2 = int(live2[np.argmin(r2[live2])])
    if net.arch == "cnn":
        clip = torch.quantile(a1.transpose(0, 1).reshape(a1.shape[1], -1)[:, :200_000], 0.999, dim=1)[:, None]
    else:
        clip = torch.quantile(a1, 0.999, dim=0)
    x64 = xte.astype(np.float64)
    p99 = np.quantile(x64, 0.99, axis=0)
    big = int(np.argmax(p99))
    nz = (x64 != 0).mean(0)
    cand = np.where((nz > 0) & (nz < 1))[0]
    sparse = int(cand[np.argmin(nz[cand])]) if len(cand) else int(np.argmin(nz))
    c = np.corrcoef(x64[:100_000].T)
    c = np.nan_to_num(c, nan=0.0); np.fill_diagonal(c, 0)
    diff = (x64[:100_000, :, None] != x64[:100_000, None, :]).any(0)
    c[~diff] = 0
    i, j = np.unravel_index(np.argmax(np.abs(c)), c.shape)
    n = len(feats)

    def clone(**kw):
        m = copy.deepcopy(net)
        for k, v in kw.items():
            setattr(m, k, v)
        return m

    def dead(unit, layer="l1"):
        m = clone(); getattr(m, layer).weight[unit] = 0; getattr(m, layer).bias[unit] = 0; return m

    def bias_flip(unit):
        m = clone(); m.l2.bias[unit] = -m.l2.bias[unit]; return m

    perm = torch.arange(n); perm[i], perm[j] = j, i
    clampv = torch.full((n,), 3.0e38); clampv[big] = float(p99[big])
    maskv = torch.ones(n); maskv[sparse] = 0
    shiftv = torch.zeros(n); shiftv[0] = net.scale[0]
    return {
        "dead_rare_unit": (dead(rare1), f"L1 unit {rare1}, active {r1[rare1]:.4%}", "localized"),
        "bias_flip_rare_unit": (bias_flip(rare2), f"L2 unit {rare2}, active {r2[rare2]:.4%}", "localized"),
        "act_clip_p999": (clone(clip1=clip.float()), "L1 activations clipped at p99.9", "localized"),
        "clamp_feature_p99": (clone(clamp=clampv), f"{feats[big]} clamped at {p99[big]:.3g}", "localized"),
        "swap_correlated": (clone(perm=perm), f"{feats[i]} <-> {feats[j]} (r={c[i, j]:.3f})", "localized"),
        "drop_sparse_feature": (clone(mask=maskv), f"{feats[sparse]} zeroed (nonzero {nz[sparse]:.4%})", "localized"),
        "dead_common_unit": (dead(common1), f"L1 unit {common1}, active {r1[common1]:.2%}", "global"),
        "scaler_shift": (clone(shift=shiftv), f"{feats[0]} shifted +1 std", "global"),
    }
