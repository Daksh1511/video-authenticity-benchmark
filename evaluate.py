"""Compare single-frame, mean pooling and temporal models on source-paired clips."""

from pathlib import Path
import csv, json, sys, time
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    roc_auc_score,
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    average_precision_score,
)
import torch
from torch import nn
from torch.nn import functional as F


class Temporal(nn.Module):
    def __init__(self):
        super().__init__()
        self.reduce = nn.Sequential(nn.Linear(2048, 64), nn.ReLU(), nn.Dropout(0.25))
        self.lstm = nn.LSTM(64, 32, batch_first=True)
        self.head = nn.Linear(32, 1)

    def forward(self, x):
        h, _ = self.lstm(self.reduce(x))
        return self.head(h[:, -1, :]).flatten()


def load(root, part):
    items = [
        torch.load(root / "features" / (f + ".pt"), weights_only=True)
        for p, a, b in json.loads((root / "pairs.json").read_text())
        if p == part
        for f in (a, b)
    ]
    return (
        torch.stack([i[0] for i in items]),
        torch.arange(len(items)) % 2,
        np.array([i[1] for i in items]),
    )


def train(x, y, v, z, seed):
    torch.manual_seed(seed)
    m = Temporal()
    opt = torch.optim.AdamW(m.parameters(), lr=0.001)
    best = float("inf")
    for epoch in range(1, 26):
        m.train()
        for j in torch.randperm(len(x)).split(32):
            loss = F.binary_cross_entropy_with_logits(m(x[j]), y[j].float())
            opt.zero_grad()
            loss.backward()
            opt.step()
        m.eval()
        with torch.no_grad():
            vl = F.binary_cross_entropy_with_logits(m(v), z.float()).item()
        if vl < best:
            best = vl
            checkpoint = {k: t.clone() for k, t in m.state_dict().items()}
            chosen = epoch
    m.load_state_dict(checkpoint)
    return m.eval(), chosen


def summarize(y, p):
    return dict(
        auc=float(roc_auc_score(y, p)),
        ap=float(average_precision_score(y, p)),
        accuracy=float(accuracy_score(y, p >= 0.5)),
        brier=float(brier_score_loss(y, p)),
        matrix=confusion_matrix(y, p >= 0.5).tolist(),
    )


def latency(fn):
    fn()
    t = time.perf_counter()
    for i in range(10):
        fn()
    return (time.perf_counter() - t) * 100


def main(root):
    torch.set_num_threads(2)
    x, y, _ = load(root, 0)
    v, z, _ = load(root, 1)
    mu = x.mean((0, 1))
    sd = x.std((0, 1)).clamp_min(0.01)
    x, v = (x - mu) / sd, (v - mu) / sd
    pools = {"single": lambda a: a[:, 3], "mean": lambda a: a.mean(1)}
    linear = {
        k: LogisticRegression(C=0.01, max_iter=500).fit(f(x), y)
        for k, f in pools.items()
    }
    nets, epochs = zip(*(train(x, y, v, z, seed) for seed in [451, 452, 453]))
    torch.save((mu, sd, [m.state_dict() for m in nets]), root / "temporal.pt")
    t, labels, hits = load(root, 2)
    t = (t - mu) / sd
    labels = labels.numpy()

    def pooled():
        return linear["mean"].predict_proba(t.mean(1))[:, 1]

    @torch.inference_mode()
    def score(a):
        return np.stack([m(a).sigmoid().numpy() for m in nets])

    seed_scores = score(t)
    preds = {k: m.predict_proba(pools[k](t))[:, 1] for k, m in linear.items()}
    preds["temporal"] = seed_scores.mean(0)
    preds["reverse"] = score(t.flip(1)).mean(0)
    p = preds["temporal"]
    stats = {k: summarize(labels, s) for k, s in preds.items()}
    rng = np.random.default_rng(451)
    boot = []
    for _ in range(2000):
        ix = (
            2 * rng.integers(len(t) // 2, size=(len(t) // 2, 1)) + np.array([0, 1])
        ).flatten()
        a = roc_auc_score(labels[ix], p[ix])
        boot.append([a, a - roc_auc_score(labels[ix], preds["mean"][ix])])
    with (root / "predictions.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(["y_true", "y_pred", "y_prob", "slice"])
        for a, b, h in zip(labels, p, hits):
            writer.writerow(
                [a, int(b >= 0.5), float(b), "all_faces" if h == 8 else "fallback_used"]
            )
    result = {
        "clips": [len(x), len(v), len(t)],
        "epochs": epochs,
        "test": stats,
        "individual_aucs": [float(roc_auc_score(labels, s)) for s in seed_scores],
        "ci95_auc_and_delta_vs_mean": np.quantile(
            boot, [0.025, 0.975], axis=0
        ).tolist(),
        "milliseconds_per_cached_test_batch": {
            "mean": latency(pooled),
            "temporal": latency(lambda: score(t)),
        },
        "frames_with_detection": int(hits.sum()),
        "test_frames": len(hits) * 8,
    }
    print(result)
    Path("metrics.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    if len(sys.argv) == 2:
        main(Path(sys.argv[1]))
    else:
        from encode import encoder, embed

        mu, sd, nets = torch.load(sys.argv[1], weights_only=True, map_location="cpu")
        x, n = embed(*encoder(), Path(sys.argv[2]))
        scores = []
        with torch.inference_mode():
            for state in nets:
                m = Temporal()
                m.load_state_dict(state)
                m.eval()
                scores.append(m(((x - mu) / sd)[None]).sigmoid().item())
        print(
            "Research score only. Do not authenticate media with this model.",
            round(float(np.mean(scores)), 4),
            "face detections",
            n,
            "/8",
        )
