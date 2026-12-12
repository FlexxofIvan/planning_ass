# Create a fresh virtual environment
python -m venv il_cartpole
source il_cartpole/bin/activate   # on Windows: il_cartpole\Scripts\activate
pip install --upgrade pip
pip install gymnasium numpy torch tqdm matplotlib

pip install "gymnasium[other]" % for video recording

I had to
pip install "gymnasium[classic-control,other]"

# Reference links for the enviroments
https://gymnasium.farama.org/environments/classic_control/cart_pole/
https://gymnasium.farama.org/api/env/

# Task 2: Behavior Cloning

Run from this directory:

```bash
il_cartpole/bin/python task_2.py
il_cartpole/bin/python -m unittest discover -s tests -v
```

Task 2 explicitly uses the optimized expert gains recorded in Task 1, without
rerunning its CEM search. The gains are set inside expert_policy(state).
The experiment compares 5/15/30 demonstration episodes and 10/30/100 epochs,
with three training seeds and 30 evaluation episodes per model. Original helper
interfaces are preserved; environment resets are unseeded, so scores vary.
Demonstrations retain the provided 200-step limit; evaluation uses 500 steps.

Task 2 saves `bc_results.png`, baseline checkpoints and demonstration datasets in
this directory, and recordings under `videos/`. Both experts are compared;
the original expert's files have the `_original` suffix.
`bc_model.pth` and `expert_data.npz` refer to the seed-0, 5-demo, 30-epoch baseline.
