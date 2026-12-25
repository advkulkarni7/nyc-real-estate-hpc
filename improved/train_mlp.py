#!/usr/bin/env python3
"""Step 4: leak-free PyTorch network on the laptop GPU.

Same inputs as the tree models. Categories (neighborhood, ZIP, building class...) get learned
embeddings; numbers are median-imputed (with missing flags) and standardised; the target is
standardised log price. Phase A picks the epoch count on 2022, phase B refits on <= 2022.
"""
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from common import FEATS, MODELS, OUT, SEED, TEST_YEAR, TRAIN_END, VAL_YEAR, metrics, save_json
from featureset import CAT, NUM, TE, add_target_encodings

torch.manual_seed(SEED)
np.random.seed(SEED)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", torch.cuda.get_device_name(0) if dev.type == "cuda" else "CPU")
NUMS = NUM + list(TE.values())


class Net(nn.Module):
    def __init__(self, cards, n_num):
        super().__init__()
        self.emb = nn.ModuleList(nn.Embedding(c + 1, min(24, int(1.6 * c ** 0.56) + 1)) for c in cards)
        d = sum(e.embedding_dim for e in self.emb) + n_num
        self.mlp = nn.Sequential(nn.Linear(d, 256), nn.ReLU(), nn.Dropout(0.1),
                                 nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.1),
                                 nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, xc, xn):
        return self.mlp(torch.cat([e(xc[:, i]) for i, e in enumerate(self.emb)] + [xn], 1)).squeeze(1)


def encode(train, others):
    train, others = train.copy(), [o.copy() for o in others]
    add_target_encodings(train, others)
    cards, cat_tr, cat_o = [], [], [[] for _ in others]
    for c in CAT:
        cats = {k: i + 1 for i, k in enumerate(sorted(train[c].astype(str).unique()))}  # 0 = unseen
        cards.append(len(cats))
        cat_tr.append(train[c].astype(str).map(cats).fillna(0).astype(int).values)
        for j, o in enumerate(others):
            cat_o[j].append(o[c].astype(str).map(cats).fillna(0).astype(int).values)
    num_tr = train[NUMS].astype(float)
    med = num_tr.median()
    miss_cols = [c for c in NUMS if num_tr[c].isna().any()]

    def numeric(f):
        x = f[NUMS].astype(float)
        flags = x[miss_cols].isna().astype(float).values
        return np.hstack([x.fillna(med).values, flags])

    xn_tr = numeric(train)
    mu, sd = xn_tr.mean(0), xn_tr.std(0) + 1e-6
    T = lambda a, dt: torch.tensor(a, dtype=dt, device=dev)
    pack = lambda cats_, xn: (T(np.stack(cats_, 1), torch.long), T((xn - mu) / sd, torch.float32))
    return cards, pack(cat_tr, xn_tr), [pack(cat_o[j], numeric(o)) for j, o in enumerate(others)]


def train(cards, data, y, epochs, val=None, yv=None):
    xc, xn = data
    ym, ys = float(y.mean()), float(y.std())
    yt = torch.tensor((y - ym) / ys, dtype=torch.float32, device=dev)
    net = Net(cards, xn.shape[1]).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    n, bs, hist = len(yt), 4096, []
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(n, device=dev)
        t0 = time.time()
        for i in range(0, n, bs):
            b = perm[i:i + bs]
            opt.zero_grad()
            loss = nn.functional.mse_loss(net(xc[b], xn[b]), yt[b])
            loss.backward()
            opt.step()
        sched.step()
        if val is not None:
            pred = predict(net, val) * ys + ym
            r = float(np.sqrt(np.mean((pred - yv) ** 2)))
            hist.append(r)
            print(f"    epoch {ep + 1:2d}: val RMSE(log) {r:.4f}  ({time.time() - t0:.1f}s)")
    return net, (ym, ys), hist


@torch.no_grad()
def predict(net, data):
    net.eval()
    xc, xn = data
    return torch.cat([net(xc[i:i + 65536], xn[i:i + 65536]) for i in range(0, len(xc), 65536)]).cpu().numpy()


df = pd.read_parquet(FEATS)
df["ROW_ID"] = np.arange(len(df))
single = df[df.BULK == 0]
tr, va = single[single.SALE_YEAR <= TRAIN_END], single[single.SALE_YEAR == VAL_YEAR]
full, te = single[single.SALE_YEAR <= VAL_YEAR], df[df.SALE_YEAR == TEST_YEAR]

EPOCHS = 30
cards, dtr, (dva,) = encode(tr, [va])
t0 = time.time()
net, (ym, ys), hist = train(cards, dtr, tr["LOG_PRICE"].values, EPOCHS, dva, va["LOG_PRICE"].values)
best_ep = int(np.argmin(hist)) + 1
print(f"  Phase A: best epoch {best_ep} of {EPOCHS} ({time.time() - t0:.0f}s)")
# re-run phase A to the best epoch so the saved validation predictions match the chosen setting
net, (ym, ys), _ = train(cards, dtr, tr["LOG_PRICE"].values, best_ep)
pv = predict(net, dva) * ys + ym

cards, dfull, (dte,) = encode(full, [te])
t0 = time.time()
net, (ym, ys), _ = train(cards, dfull, full["LOG_PRICE"].values, best_ep)
fit_s = time.time() - t0
pt = predict(net, dte) * ys + ym
torch.save(net.state_dict(), f"{MODELS}/mlp_final.pt")

params = sum(p.numel() for p in net.parameters())
vm = metrics(np.exp(va["LOG_PRICE"].values), np.exp(pv))
print(f"  MLP: {params:,} parameters, 2022 validation median error {vm['median_ape_pct']:.1f}%, R² {vm['r2']:.3f}")
pd.concat([pd.DataFrame({"ROW_ID": va["ROW_ID"].values, "split": "val", "p_mlp": pv}),
           pd.DataFrame({"ROW_ID": te["ROW_ID"].values, "split": "test", "p_mlp": pt})]
          ).to_parquet(f"{OUT}/preds_mlp.parquet", index=False)
save_json("mlp_report.json", {"device": torch.cuda.get_device_name(0) if dev.type == "cuda" else "CPU",
                              "parameters": params, "epochs": best_ep, "val_curve_rmse_log": hist,
                              "refit_seconds": round(fit_s, 1), "val_metrics": vm})
