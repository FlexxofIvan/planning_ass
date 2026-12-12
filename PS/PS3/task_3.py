from copy import deepcopy

import matplotlib.pyplot as plt
import numpy as np
import torch
from data_generation import collectors
from eval import evaluate_policy
from policy import Net_IL, expert_policy
from train import train_bc, train_dagger
from visualize import record_policy_episode

# --------------------------------------------------------
# A. DAgger pseudocode
# --------------------------------------------------------

# D = collect_expert_data(episodes=5)    # Reuse data collection
# model = Net_IL()                     # Reuse network architecture
# model = train_bc(model, D)           # Reuse BC training
#
# for iteration in range(iterations):
#     D_new = collect_dagger_data(model)  # New function
#     D = concatenate(D, D_new)           # Dataset aggregation
#     model = train_bc(model, D)          # Reuse BC training
#     evaluate_policy(model)             # Reuse evaluation
#
# During rollouts, the learner controls the environment,
# while the expert labels the visited states.
#
# gamma = 0: only the learner's actions are executed.


# --------------------------------------------------------
# B. Implementation
# --------------------------------------------------------

# DAgger data collection is implemented in data_generation.py.
# The training process is implemented in train_dagger in train.py.
#
# The network architecture and BC loss remain unchanged.
# Each iteration extends the dataset and updates the current model.


# --------------------------------------------------------
# C-D. Experiments
# --------------------------------------------------------

configs = [(25, 1), (5, 2), (5, 5)]
episode_budgets = [5, 10, 15, 30]
seeds = [0, 1, 2]

epochs = 30
batch_size = 64
lr = 1e-3
max_steps = 200
eval_episodes = 30

torch.set_num_threads(1)

bc_results = {}
dagger_results = {}


for expert_name, collect_data in collectors.items():

    expert = expert_policy

    if expert_name == "original":
        expert = lambda state: int(
            np.dot([-2.0, -2.0, 12.0, 3.0], state) > 0
        )

    for seed in seeds:

        torch.manual_seed(seed)

        # Initial BC model trained on 5 expert episodes

        states, actions = collect_data(
            episodes=5,
            max_steps=max_steps,
        )

        initial_model = Net_IL(input_dim=4, out_dim=1)
        initial_weights = deepcopy(initial_model.state_dict())

        initial_model = train_bc(
            initial_model,
            states,
            actions,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
        ).cpu()

        initial_score = evaluate_policy(
            initial_model,
            episodes=eval_episodes,
        )

        initial_steps = epochs * (
            (len(states) + batch_size - 1) // batch_size
        )

        bc_results.setdefault((expert_name, 5), []).append(
            [initial_score, len(states), initial_steps]
        )

        # ------------------------------------------------
        # Behavior Cloning
        # ------------------------------------------------

        # Each BC model starts from the same initial weights.
        # Expert datasets are extended to the required budget.

        bc_states = states.copy()
        bc_actions = actions.copy()
        collected_episodes = 5

        for budget in episode_budgets[1:]:

            new_states, new_actions = collect_data(
                episodes=budget - collected_episodes,
                max_steps=max_steps,
            )

            bc_states = np.concatenate([bc_states, new_states])
            bc_actions = np.concatenate([bc_actions, new_actions])
            collected_episodes = budget

            torch.manual_seed(seed)

            model = Net_IL(input_dim=4, out_dim=1)
            model.load_state_dict(initial_weights)

            model = train_bc(
                model,
                bc_states,
                bc_actions,
                epochs=epochs,
                batch_size=batch_size,
                lr=lr,
            ).cpu()

            score = evaluate_policy(
                model,
                episodes=eval_episodes,
            )

            optimizer_steps = epochs * (
                (len(bc_states) + batch_size - 1) // batch_size
            )

            bc_results.setdefault((expert_name, budget), []).append(
                [score, len(bc_states), optimizer_steps]
            )

            print(
                f"BC | {expert_name} | Seed: {seed} | "
                f"Episodes: {budget} | Return: {score:.2f}"
            )

            if seed == 0 and budget == 30:
                record_policy_episode(
                    model,
                    video_folder=f"videos/task_3/{expert_name}/bc_30",
                )

        # ------------------------------------------------
        # DAgger
        # ------------------------------------------------

        # All configurations start from the same BC checkpoint
        # and the same initial five expert demonstrations.

        for iterations, episodes_per_iter in configs:

            torch.manual_seed(seed)

            model = deepcopy(initial_model)
            history = []

            model = train_dagger(
                model,
                states.copy(),
                actions.copy(),
                iterations=iterations,
                episodes_per_iter=episodes_per_iter,
                max_steps=max_steps,
                epochs=epochs,
                batch_size=batch_size,
                lr=lr,
                expert=expert,
                history=history,
            ).cpu()

            scores = [initial_score]
            pairs = [len(states)]
            optimizer_steps = [initial_steps]

            for row in history:
                scores.append(row["mean_return"])
                pairs.append(row["pairs"])
                optimizer_steps.append(
                    row["optimizer_steps"] + initial_steps
                )

            dagger_results.setdefault(
                (expert_name, iterations, episodes_per_iter), []
            ).append([scores, pairs, optimizer_steps])

            print(
                f"DAgger | {expert_name} | Seed: {seed} | "
                f"Config: {iterations}x{episodes_per_iter} | "
                f"Return: {scores[-1]:.2f}"
            )

            if seed == 0:
                record_policy_episode(
                    model,
                    video_folder=(
                        f"videos/task_3/{expert_name}/"
                        f"dagger_{iterations}x{episodes_per_iter}"
                    ),
                )


# --------------------------------------------------------
# C. DAgger learning dynamics
# --------------------------------------------------------

fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)

for ax, expert_name in zip(axes, collectors):

    for iterations, episodes_per_iter in configs:

        runs = dagger_results[
            expert_name, iterations, episodes_per_iter
        ]

        scores = np.array([run[0] for run in runs])

        ax.errorbar(
            np.arange(iterations + 1),
            scores.mean(axis=0),
            yerr=scores.std(axis=0),
            marker="o",
            capsize=3,
            label=f"{episodes_per_iter} episodes per iteration",
        )

    ax.axhline(500, linestyle="--", label="Maximum return")
    ax.set_title(f"{expert_name.capitalize()} expert")
    ax.set_xlabel("DAgger iteration")
    ax.set_ylabel("Mean episode return")
    ax.legend()
    ax.grid(alpha=0.3)

fig.tight_layout()
fig.savefig("dagger_learning_dynamics.png", dpi=200)


# --------------------------------------------------------
# D. BC vs DAgger
# --------------------------------------------------------

fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)

for ax, expert_name in zip(axes, collectors):

    bc_scores = np.array([
        np.array(bc_results[expert_name, budget])[:, 0]
        for budget in episode_budgets
    ])

    ax.errorbar(
        episode_budgets,
        bc_scores.mean(axis=1),
        yerr=bc_scores.std(axis=1),
        marker="o",
        capsize=4,
        label="BC",
    )

    for iterations, episodes_per_iter in configs:

        runs = dagger_results[
            expert_name, iterations, episodes_per_iter
        ]

        scores = np.array([run[0] for run in runs])

        budgets = 5 + np.arange(iterations + 1) * episodes_per_iter

        ax.errorbar(
            budgets,
            scores.mean(axis=0),
            yerr=scores.std(axis=0),
            marker="o",
            capsize=3,
            label=f"DAgger ({episodes_per_iter} ep/iter)",
        )

    ax.axhline(500, linestyle="--", label="Maximum return")
    ax.set_title(f"{expert_name.capitalize()} expert")
    ax.set_xlabel("Total collected episodes")
    ax.set_ylabel("Mean episode return")
    ax.legend()
    ax.grid(alpha=0.3)

fig.tight_layout()
fig.savefig("bc_vs_dagger.png", dpi=200)


# --------------------------------------------------------
# Results
# --------------------------------------------------------

for (expert_name, budget), runs in bc_results.items():

    values = np.array(runs)
    score, pairs, steps = values.mean(axis=0)

    print(
        f"BC | {expert_name} | Episodes: {budget} | "
        f"Return: {score:.2f} +/- {values[:, 0].std():.2f} | "
        f"Pairs: {pairs:.0f} | Optimizer steps: {steps:.0f}"
    )


for (expert_name, iterations, episodes_per_iter), runs in dagger_results.items():

    scores = np.array([run[0] for run in runs])
    pairs = np.array([run[1] for run in runs])
    steps = np.array([run[2] for run in runs])

    for iteration in range(iterations + 1):

        budget = 5 + iteration * episodes_per_iter

        if budget not in episode_budgets and iteration != iterations:
            continue

        print(
            f"DAgger | {expert_name} | "
            f"Episodes per iteration: {episodes_per_iter} | "
            f"Total episodes: {budget} | "
            f"Return: {scores[:, iteration].mean():.2f} "
            f"+/- {scores[:, iteration].std():.2f} | "
            f"Pairs: {pairs[:, iteration].mean():.0f} | "
            f"Optimizer steps: {steps[:, iteration].mean():.0f}"
        )


# --------------------------------------------------------
# Discussion
# --------------------------------------------------------

# DAgger addresses distribution shift by collecting states
# visited by the learner rather than only by the expert.
#
# A more accurate imitation of a suboptimal expert does not
# necessarily improve control performance.
#
# Equal episode budgets do not imply equal numbers of
# state-action pairs or optimizer steps.
#
# BC performs 30 training epochs, while DAgger performs
# 30 additional epochs on the accumulated dataset per iteration.
# Therefore, the comparison does not isolate the effect of
# data aggregation from the larger optimization budget.
#
# Error bars represent standard deviation across three training runs.
# Environment resets remain unseeded.


# DAgger initially improves performance with both experts.
# However, further data aggregation degrades performance
# when using the original, suboptimal expert.
#
# A possible explanation is that the original expert provides
# poor corrective actions in states visited by the learner.
# Further training may also lead to closer imitation of
# the suboptimal expert.
#
# DAgger addresses distribution shift but does not improve
# the quality of expert actions themselves.
#
# With the optimized expert, DAgger reaches near-optimal
# performance with substantially fewer episodes than BC.
#
# These results suggest that the effectiveness of DAgger
# strongly depends on expert quality, particularly outside
# the original demonstration distribution.

plt.show()