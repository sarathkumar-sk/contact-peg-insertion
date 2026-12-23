"""Summarise results/*.json into a table and figure, and render a side-by-side demo GIF."""
import glob
import json

import imageio.v2 as imageio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
import torch

from env import PegEnv
from train import EVAL_SEEDS, Policy, net_act, rollout

base = json.load(open("results/baselines.json"))
rows = {"Straight down": [base["straight_down"]],
        "Policy, no force": [json.load(open(f)) for f in sorted(glob.glob("results/noforce_*.json"))],
        "Spiral search": [base["spiral_search"]],
        "Policy + force/torque": [json.load(open(f)) for f in sorted(glob.glob("results/force_*.json"))]}

print("| Controller | Runs | Success (mean, min-max) | Median time |\n|---|---|---|---|")
for k, r in rows.items():
    s = [100 * x["success"] for x in r]
    t = np.mean([x["median_time_s"] for x in r])
    print(f"| {k} | {len(r)} | {np.mean(s):.1f}% ({min(s):.1f}-{max(s):.1f}) | {t:.1f} s |")

fig, ax = plt.subplots(figsize=(6.4, 2.8))
for i, (k, r) in enumerate(rows.items()):
    s = [100 * x["success"] for x in r]
    ax.barh(i, np.mean(s), color="#2b6cb0" if "force/torque" in k else "#a0aec0", height=.6)
    if len(s) > 1:
        ax.plot(s, [i] * len(s), "k.", ms=5)
    ax.text(max(s) + 2, i, f"{np.mean(s):.1f}%", va="center")
ax.set_yticks(range(len(rows)), rows)
ax.set_xlim(0, 115)
ax.set_xlabel("Insertion success on 200 unseen episodes (%); dots = training seeds")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig("results/success.png", dpi=160)


def frames(mode, seed):
    net = Policy()
    net.load_state_dict(torch.load(f"results/{mode}_0.pt"))
    env, act, out = PegEnv(), net_act(net), []
    ren = mujoco.Renderer(env.m, 300, 400)

    def rec(e, o, x):
        ren.update_scene(e.d, "cam")
        out.append(ren.render().copy())
        return act(e, o, x)
    ok = rollout(env, seed, rec, mode)[0]["ok"]
    ren.close()
    return out, ok


# First unseen episode where only the force policy succeeds
for s in EVAL_SEEDS:
    a, oka = frames("noforce", s)
    if oka:
        continue
    b, okb = frames("force", s)
    if okb:
        break
n = min(max(len(a), len(b)), 120)
pad = lambda f: (f + [f[-1]] * n)[:n]
imageio.mimsave("results/demo.gif", [np.hstack(p) for p in zip(pad(a), pad(b))], duration=50, loop=0)
imageio.imwrite("results/demo_last_frame.png", np.hstack([pad(a)[-1], pad(b)[-1]]))
print("demo episode seed", s, "(left: no force, right: force)")
