# Contact-aware peg insertion in MuJoCo

Does force/torque sensing help a learned policy insert a peg when it is told the wrong hole position?

![Success rates](results/success.png)

| Controller | Training seeds | Success (mean, min-max) | Median time when successful |
|---|---|---|---|
| Straight down | - | 5.5% | 1.7 s |
| Learned policy, no force | 3 | 42.7% (31.5-56.5) | 4.2 s |
| Spiral search (classical) | - | 92.5% | 4.1 s |
| **Learned policy + force/torque** | 3 | **100% (100-100)** | **2.2 s** |

Each controller is tested on the same 200 episodes, which are never used in training.

![Demo](results/demo.gif)

Left: the policy without force. Right: the policy with force. This is one episode, chosen because only the force policy succeeds.

## Task
- 20 mm square peg, 22 mm square hole (1 mm clearance per side), position-controlled 3-axis gantry.
- The estimated hole position is wrong by up to 6 mm, standing in for camera error. Friction varies from 0.2 to 0.5.
- Success: the peg tip gets 20 mm into the hole within 10 s.

## Method
- **Why force helps:** when the peg lands off-centre, it is supported only on one side. That produces a torque at the wrist which points to where the hole is.
- **Teacher:** knows the true hole position and slides the peg towards it. It is used only to label training data.
- **Student:** a small neural network. It sees the last 8 readings of peg position relative to the *estimated* hole, plus 6 force/torque values. It outputs a velocity.
- **DAgger:** the student acts, the teacher labels what it should have done, and the student retrains on all the data. 5 rounds of 150 episodes.
- **Comparison:** the "no force" policy is identical, with its 6 force/torque inputs set to zero.

## Limitations
- Simulation only, with one peg shape, no rotation error and simple sensor noise.
- The camera is represented by a position error. There are no images and no language, so this is not a VLA model.
- The spiral search was not tuned, so 92.5% is not its upper limit.

## Run it
```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python train.py --mode baselines
python train.py --mode force --seed 0
python train.py --mode noforce --seed 0
python report.py
```
Repeat training with seeds 1 and 2 for the full table. Each run takes a few minutes on a laptop CPU.

Developed with Claude Code.
