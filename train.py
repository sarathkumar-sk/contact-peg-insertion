"""Teacher-student imitation learning (DAgger) for contact-rich insertion.

python train.py --mode force   --seed 0     position + force/torque history
python train.py --mode noforce --seed 0     identical, but force/torque is zeroed
python train.py --mode baselines            straight-down, spiral search, teacher
"""
import argparse, json, os, time
import numpy as np
import torch
import torch.nn as nn
from env import PegEnv, Spiral, teacher, V_MAX, CTRL_HZ

HIST = 8
SCALE = np.array([.005, .005, .01, 2, 2, 4, .05, .05, .02])
EVAL_SEEDS = range(1_000_000, 1_000_200)   # never used in training


class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(9 * HIST, 256), nn.ReLU(),
                                 nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 3))

    def forward(self, x):
        return self.net(x)


def rollout(env, seed, act, mode="force", label=False):
    """act(env, obs, stacked) -> velocity. Returns metrics and (stacked obs, teacher action) data."""
    def scaled(o):
        o = o / SCALE
        if mode == "noforce":
            o[3:] = 0
        return o
    o = env.reset(seed)
    h = [scaled(o)] * HIST
    X, Y, done, ok = [], [], False, False
    while not done:
        x = np.concatenate(h).astype(np.float32)
        if label:
            X.append(x); Y.append(teacher(env) / V_MAX)
        o, done, ok = env.step(act(env, o, x))
        h = h[1:] + [scaled(o)]
    return dict(ok=bool(ok), time=env.t / CTRL_HZ, peak=env.peak), X, Y


def evaluate(env, make_act, mode="force"):
    R = [rollout(env, s, make_act(), mode)[0] for s in EVAL_SEEDS]
    good = [r for r in R if r["ok"]]
    return dict(success=float(np.mean([r["ok"] for r in R])), n=len(R),
                median_time_s=float(np.median([r["time"] for r in good])) if good else None,
                median_peak_force_N=float(np.median([r["peak"] for r in R])))


def net_act(net):
    def act(env, o, x):
        with torch.no_grad():
            return net(torch.from_numpy(x)[None])[0].numpy().astype(float) * V_MAX
    return act


def train(mode, seed, rounds=5, eps=150, updates=1500):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    env, net = PegEnv(), Policy()
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    X, Y = [], []
    for k in range(rounds):
        act = (lambda e, o, x: teacher(e)) if k == 0 else net_act(net)
        oks = []
        for i in range(eps):
            r, a, b = rollout(env, 10_000 * (seed + 1) + 1000 * k + i, act, mode, label=True)
            X += a; Y += b; oks.append(r["ok"])
        XT, YT = torch.tensor(np.array(X)), torch.tensor(np.array(Y), dtype=torch.float32)
        for _ in range(updates):
            j = torch.from_numpy(rng.integers(0, len(XT), 512))
            loss = ((net(XT[j]) - YT[j]) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        print(f"{mode} seed {seed} round {k}: rollout success {np.mean(oks):.2f}, "
              f"{len(XT)} samples, loss {loss.item():.4f}", flush=True)
    return env, net


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["force", "noforce", "baselines"], required=True)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    torch.set_num_threads(1); os.makedirs("results", exist_ok=True); t0 = time.time()
    if a.mode == "baselines":
        env = PegEnv()
        res = {
            "straight_down": evaluate(env, lambda: lambda e, o, x: np.array([0, 0, -V_MAX])),
            "spiral_search": evaluate(env, lambda: (lambda s: lambda e, o, x: s(o))(Spiral())),
            "privileged_teacher": evaluate(env, lambda: lambda e, o, x: teacher(e))}
        name = "baselines"
    else:
        env, net = train(a.mode, a.seed)
        res = evaluate(env, lambda: net_act(net), a.mode)
        name = f"{a.mode}_{a.seed}"
        torch.save(net.state_dict(), f"results/{name}.pt")
    json.dump(res, open(f"results/{name}.json", "w"), indent=1)
    print(name, json.dumps(res), f"{time.time()-t0:.0f}s")
