"""Causal player tracking with a one-frame guard before the forecast interval."""

import numpy as np
import torch
from scipy.special import expit
from sklearn.metrics import average_precision_score, roc_auc_score
from torch import nn

from ..models.nested import YEARS, metrics
from ..timing import KEY


def frame_targets(ttp, stop, blocked):
    """Half-open bins [t,t+100ms). Clock times are rounded to integer ms."""
    times = np.arange(26) * 100
    t = np.rint(np.nan_to_num(ttp, nan=1e6) * 1000)[:, None]
    end = np.rint(stop * 1000)[:, None]
    first = np.minimum(t, end)
    live = times < first
    y = (blocked[:, None] == 1) & (t <= end) & (times <= t) & (t < times + 100)
    return y, live | y, live


def channels(x, y, s, direction, orientation, side):
    # Backward differences only. No centered filter, future interpolation or full-play normalization.
    theta = np.deg2rad(direction)
    v = np.stack([s * np.sin(theta), s * np.cos(theta)], axis=-1)
    acc = np.diff(v, axis=1, prepend=v[:, :1]) * 10
    tangent = v / np.maximum(s[..., None], 0.5)
    at = (acc * tangent).sum(-1)
    an = tangent[..., 0] * acc[..., 1] - tangent[..., 1] * acc[..., 0]
    angle = np.deg2rad(orientation - direction)
    pen = v[..., 0] * side[:, None]
    lat = v[..., 1] * side[:, None]
    return np.stack(
        [
            pen,
            lat,
            s,
            at,
            an,
            abs(an) / np.maximum(s**2, 0.25),
            np.where(s >= 0.5, np.cos(angle), 0.0),
            np.where(s >= 0.5, np.sin(angle), 0.0),
        ],
        axis=-1,
    )


def dataset(db, d):
    raw = db.sql("""with w as (select game_id,play_id,nfl_id,ms-anchor as elapsed,x,y,s,dir,o
        from tracked join clocks using(game_id,play_id,nfl_id) where anchors=1 and ms-anchor between 0 and 2500),
        good as (select game_id,play_id,nfl_id from w group by 1,2,3 having count(*)=26
        and count(distinct elapsed)=26 and countif(elapsed%100!=0)=0)
        select * from w semi join good using(game_id,play_id,nfl_id) order by game_id,play_id,nfl_id,elapsed""").df()
    meta = raw.iloc[::26][KEY].merge(d, on=KEY, validate="1:1", how="left")
    side = np.where(meta.play_direction == "left", 1.0, -1.0)
    dynamic = channels(
        *(raw[k].to_numpy(float).reshape(-1, 26) for k in ["x", "y", "s", "dir", "o"]),
        side,
    )
    # Lag inputs even on an exact event timestamp. A constant token starts each snap.
    dynamic = np.concatenate([np.zeros_like(dynamic[:, :1]), dynamic[:, :-1]], axis=1)
    static = (
        meta[["down", "yards_to_go", "weight"]]
        .assign(lined_up_interior=1.0)
        .to_numpy(float)
    )
    x = np.concatenate([dynamic, np.repeat(static[:, None], 26, axis=1)], axis=-1)
    if not np.isfinite(x).all():
        raise ValueError("Invalid frame measurements")
    y, mask, live = frame_targets(
        meta.ttp.to_numpy(), meta.stop.to_numpy(), meta.blocked.to_numpy()
    )
    return meta, x.astype("float32"), y, mask, live


class HazardTransformer(nn.Module):
    def __init__(self, inputs=12, width=24):
        super().__init__()
        self.project = nn.Linear(inputs, width)
        self.pos = nn.Parameter(torch.randn(1, 26, width) * 0.1)
        self.blocks = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    width, 4, 48, 0.1, batch_first=True, activation="gelu"
                )
                for _ in range(2)
            ]
        )
        self.head = nn.Linear(width, 1)
        nn.init.constant_(self.head.bias, -6.0)
        self.register_buffer("mask", torch.ones(26, 26, dtype=torch.bool).triu(1))

    def forward(self, x):
        z = self.project(x) + self.pos[:, : x.size(1)]
        for block in self.blocks:
            z = block(z, src_mask=self.mask[: x.size(1), : x.size(1)])
        return self.head(z).squeeze(-1)


def network(a, b, y, mask, seed):
    torch.manual_seed(seed)
    model = HazardTransformer()
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.02)
    x = torch.tensor(a)
    target = torch.tensor(y, dtype=torch.float32)
    valid = torch.tensor(mask)
    for _ in range(10):
        for idx in torch.randperm(len(a)).split(128):
            pred = model(x[idx])
            loss = nn.functional.binary_cross_entropy_with_logits(
                pred[valid[idx]], target[idx][valid[idx]]
            )
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
    model.eval()
    with torch.no_grad():
        return torch.cat([model(t) for t in torch.tensor(b).split(256)]).numpy()


def frame_metrics(z, y):
    z = z.astype(float)
    r = metrics(z, y.astype(float), np.ones(len(y)))
    r.pop("delta_vs_mean")
    r.update(auc=roc_auc_score(y, z), ap=average_precision_score(y, z))
    return r


def predict(meta, x, y, mask):
    from lightgbm import LGBMClassifier

    torch.set_num_threads(3)
    forecasts = {
        name: np.empty(y.shape) for name in ["time", "lightgbm", "transformer"]
    }
    folds = {}
    for year in YEARS:
        te = (meta.draft_year == year).to_numpy()
        tr = ~te
        assert set(meta.nfl_id[te]).isdisjoint(meta.nfl_id[tr])
        valid = mask[tr]
        values = x[tr][valid].astype(float)
        scaled = np.clip(
            (x - values.mean(0)) / np.maximum(values.std(0), 1e-6), -8, 8
        ).astype("float32")
        scaled[~mask] = 0
        a, b = scaled[tr], scaled[te]
        rate = (y[tr].sum(0) + 0.5) / (valid.sum(0) + 1)
        forecasts["time"][te] = np.log(rate / (1 - rate))
        tree = LGBMClassifier(
            n_estimators=110,
            learning_rate=0.055,
            num_leaves=9,
            min_child_samples=250,
            reg_lambda=5,
            random_state=2027,
            n_jobs=3,
            verbosity=-1,
        )
        xt = np.concatenate(
            [scaled, np.broadcast_to(np.arange(26), y.shape)[..., None]], axis=2
        )
        tree.fit(xt[tr][valid], y[tr][valid])
        forecasts["lightgbm"][te] = tree.predict(
            xt[te].reshape(-1, 13), raw_score=True
        ).reshape(-1, 26)
        forecasts["transformer"][te] = network(a, b, y[tr], valid, year + 2027)
        folds[str(year)] = {
            "train": int(tr.sum()),
            "test": int(te.sum()),
            "events": int(y[te].sum()),
            "players": meta.nfl_id[te].nunique(),
            "models": {
                k: frame_metrics(z[te][mask[te]], y[te][mask[te]])
                for k, z in forecasts.items()
            },
        }
        print(year, folds[str(year)]["events"], flush=True)
    return forecasts, folds


def cumulative(z, mask):
    return 1 - np.cumprod(1 - np.where(mask, expit(z), 0), axis=1)
