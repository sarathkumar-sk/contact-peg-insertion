"""Peg-in-hole insertion in MuJoCo with a simulated wrist force/torque sensor.

A square peg on a compliant 3-axis gantry must enter a hole with 1 mm clearance
per side. The controller only gets a wrong estimate of the hole position (up to
6 mm off, standing in for camera error), so it has to use contact to find it.
"""
import mujoco
import numpy as np

PEG, CLEAR, DEPTH = 0.010, 0.001, 0.030   # half-width, clearance, hole depth [m]
CTRL_HZ, SUBSTEPS, MAX_STEPS = 20, 25, 200
V_MAX = 0.02           # largest commanded speed [m/s]
LEAD = 0.010           # commanded target may lead the peg by this much [m]
MAX_EST_ERR = 0.006    # radius of the hole-position error [m]
SUCCESS_Z = -0.020     # peg tip this far below the surface counts as inserted


def _xml():
    h, w = PEG + CLEAR, 0.04
    c, s = (h + w) / 2 + 0, (w - h) / 2
    walls = "".join(
        f'<geom type="box" pos="{x} {y} {-DEPTH/2}" size="{a} {b} {DEPTH/2}" rgba=".6 .65 .7 1"/>'
        for x, y, a, b in [(c, 0, s, w), (-c, 0, s, w), (0, c, h, s), (0, -c, h, s)])
    axes = "".join(f'<joint name="{n}" type="slide" axis="{a}" damping="5"/>'
                   for n, a in [("x", "1 0 0"), ("y", "0 1 0"), ("z", "0 0 1")])
    acts = "".join(f'<position joint="{n}" kp="400" kv="35"/>' for n in "xyz")
    return f"""
<mujoco><option timestep="0.002" integrator="implicitfast" cone="elliptic"/>
<visual><global offwidth="640" offheight="480"/></visual>
<worldbody><light pos="0 -.2 .5"/><camera name="cam" pos="0.10 -0.14 0.10" xyaxes="0.81 0.58 0 -0.29 0.41 0.86"/>
{walls}
<body name="gantry" gravcomp="1">{axes}<geom type="sphere" size=".004" pos="0 0 .055" mass=".3" contype="0" conaffinity="0"/>
 <body name="peg" gravcomp="1"><site name="wrist" pos="0 0 .05"/>
  <geom name="peg" type="box" pos="0 0 .025" size="{PEG} {PEG} .025" mass=".1" rgba=".9 .5 .2 1"/></body></body>
</worldbody><actuator>{acts}</actuator>
<sensor><force site="wrist"/><torque site="wrist"/></sensor></mujoco>"""


class PegEnv:
    """Observation: 3 position values relative to the estimated hole + 6 force/torque values."""

    def __init__(self):
        self.m = mujoco.MjModel.from_xml_string(_xml())
        self.d = mujoco.MjData(self.m)

    def reset(self, seed):
        self.rng = np.random.default_rng(seed)
        mujoco.mj_resetData(self.m, self.d)
        self.m.geom_friction[:, 0] = self.rng.uniform(0.2, 0.5)
        r, a = MAX_EST_ERR * np.sqrt(self.rng.random()), self.rng.uniform(0, 2 * np.pi)
        self.est = np.array([r * np.cos(a), r * np.sin(a), 0.0])  # the true hole is at the origin
        self.d.qpos[:] = self.est + [0, 0, 0.012]
        self.target = self.d.qpos.copy()
        self.d.ctrl[:] = self.target
        mujoco.mj_forward(self.m, self.d)
        self.t, self.peak = 0, 0.0
        return self.obs()

    def obs(self):
        ft = self.d.sensordata.copy()
        ft[:3] += self.rng.normal(0, 0.1, 3)      # N
        ft[3:] += self.rng.normal(0, 0.001, 3)    # Nm
        return np.concatenate([self.d.qpos - self.est, ft])

    def step(self, v):
        """v: commanded tip velocity [m/s]. Returns observation, done, success."""
        self.target += np.clip(v, -V_MAX, V_MAX) / CTRL_HZ
        self.target = np.clip(self.target, self.d.qpos - LEAD, self.d.qpos + LEAD)
        self.d.ctrl[:] = self.target
        mujoco.mj_step(self.m, self.d, SUBSTEPS)
        self.t += 1
        self.peak = max(self.peak, float(np.linalg.norm(self.d.sensordata[:3])))
        ok = self.d.qpos[2] < SUCCESS_Z
        return self.obs(), ok or self.t >= MAX_STEPS, ok


def teacher(env):
    """Privileged teacher: knows the true hole. Only used to label training data."""
    v = np.array([0.0, 0.0, -V_MAX])
    if env.d.qpos[2] < 0.001:
        v[:2] = np.clip(-3.0 * env.d.qpos[:2], -0.015, 0.015)
    return v


class Spiral:
    """Classical baseline: press down and spiral outwards from the estimate."""

    def __init__(self, pitch=0.0015, speed=0.015):
        self.k, self.speed, self.th = pitch / (2 * np.pi), speed, 0.0

    def __call__(self, obs):
        v = np.array([0.0, 0.0, -V_MAX])
        if -0.002 < obs[2] < 0.001:
            r = self.k * self.th
            self.th += self.speed / max(r, 0.0008) / CTRL_HZ
            r = self.k * self.th
            goal = r * np.array([np.cos(self.th), np.sin(self.th)])
            v[:2] = (goal - obs[:2]) * 8
        return v
