import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import torch
from data_generation import collectors
from eval import evaluate_policy
from policy import Net_IL
from train import train_bc
from visualize import record_policy_episode

# --------------------------------------------------------
# A. Randomly initialized policy
# --------------------------------------------------------

torch.manual_seed(42)

random_model = Net_IL(input_dim=4, out_dim=1)

random_score = evaluate_policy(random_model, episodes=30)

print(f"Random policy mean episode length: {random_score:.2f}")

record_policy_episode(
    random_model,
    video_folder="videos/random_policy",
)

# A randomly initialized neural network is used as a baseline.
# Its actions are determined by the sign of the output logit.
# The network is not trained on expert demonstrations.


# --------------------------------------------------------
# B. Training loss
# --------------------------------------------------------

# Behavior Cloning is formulated as a binary classification problem.
#
# Given a dataset of expert state-action pairs (s_i, a_i),
# the network predicts a single logit:
#
#     z_i = f_theta(s_i)
#
# The probability of action 1 is:
#
#     p_i = sigmoid(z_i)
#
# The binary cross-entropy loss is:
#
#     L = -mean(a_i * log(p_i) + (1 - a_i) * log(1 - p_i))
#
# BCEWithLogitsLoss combines the sigmoid transformation and
# binary cross-entropy in a numerically stable formulation.


# --------------------------------------------------------
# C. Training implementation
# --------------------------------------------------------

# The training loop is implemented in train.py.
# The shapes of the predicted logits and target actions
# must match: (batch_size, 1).
#
# The network outputs raw logits, so no sigmoid transformation
# is applied before computing BCEWithLogitsLoss.


def dataset_loss(model, states, actions):
    model.eval()

    with torch.no_grad():
        logits = model(torch.as_tensor(states, dtype=torch.float32))
        labels = torch.as_tensor(actions, dtype=torch.float32)
        labels = labels.reshape_as(logits)

        return torch.nn.functional.binary_cross_entropy_with_logits(
            logits, labels
        ).item()


# --------------------------------------------------------
# D. Experiments
# --------------------------------------------------------

demo_episodes = [5, 15, 30]
epoch_values = [10, 30, 100]
seeds = [0, 1, 2]

results = {}

for expert_name, collect_data in collectors.items():
    # Keep the optimized baseline filenames for Task 3.
    suffix = "_original" if expert_name == "original" else ""
    for episodes in demo_episodes:
        for epochs in epoch_values:
            results[expert_name, episodes, epochs] = []

        for seed in seeds:
            states, actions = collect_data(
                episodes=episodes,
                max_steps=200,
            )

            for epochs in epoch_values:
                torch.manual_seed(seed)

                model = Net_IL(input_dim=4, out_dim=1)

                initial_loss = dataset_loss(model, states, actions)

                model = train_bc(
                    model,
                    states=states,
                    actions=actions,
                    epochs=epochs,
                )

                model.cpu()

                final_loss = dataset_loss(model, states, actions)
                score = evaluate_policy(model, episodes=30)

                results[expert_name, episodes, epochs].append(
                    [initial_loss, final_loss, score]
                )

                print(
                    f"Expert: {expert_name} | Demos: {episodes:2d} | "
                    f"Epochs: {epochs:3d} | "
                    f"Seed: {seed} | "
                    f"Loss: {initial_loss:.4f} -> {final_loss:.4f} | "
                    f"Return: {score:.2f}"
                )

                # Save the baseline model for Task 3.
                if episodes == 5 and epochs == 30 and seed == 0:
                    torch.save(model.state_dict(), f"bc_model{suffix}.pth")

                    np.savez_compressed(
                        f"expert_data{suffix}.npz",
                        states=states,
                        actions=actions,
                    )

                    record_policy_episode(
                        model,
                        video_folder=f"videos/bc_5_demos{suffix}",
                    )

                # Visualize the model trained on more demonstrations.
                if episodes == 30 and epochs == 100 and seed == 0:
                    record_policy_episode(
                        model,
                        video_folder=f"videos/bc_30_demos{suffix}",
                    )


# --------------------------------------------------------
# Experiment results
# --------------------------------------------------------

for (expert_name, episodes, epochs), values in results.items():
    values = np.array(values)

    initial_loss, final_loss, mean_score = values.mean(axis=0)
    std_score = values[:, 2].std()

    print(
        f"Expert: {expert_name} | Demos: {episodes:2d} | "
        f"Epochs: {epochs:3d} | "
        f"Loss: {initial_loss:.4f} -> {final_loss:.4f} | "
        f"Return: {mean_score:.2f} +/- {std_score:.2f}"
    )


# --------------------------------------------------------
# Visualize results
# --------------------------------------------------------

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

for expert_name in collectors:
    for episodes in demo_episodes:
        losses = []
        scores = []
        stds = []

        for epochs in epoch_values:
            values = np.array(results[expert_name, episodes, epochs])

            losses.append(values[:, 1].mean())
            scores.append(values[:, 2].mean())
            stds.append(values[:, 2].std())

        axes[0].plot(
            epoch_values,
            losses,
            marker="o",
            label=f"{expert_name}, {episodes} demos",
            linestyle="--" if expert_name == "original" else "-",
            color=f"C{demo_episodes.index(episodes)}",
        )

        axes[1].errorbar(
            epoch_values,
            scores,
            yerr=stds,
            marker="o",
            capsize=4,
            label=f"{expert_name}, {episodes} demos",
            linestyle="--" if expert_name == "original" else "-",
            color=f"C{demo_episodes.index(episodes)}",
        )

axes[0].set_xlabel("Training epochs")
axes[0].set_ylabel("Final BCE loss")
axes[0].set_yscale("log")

axes[1].set_xlabel("Training epochs")
axes[1].set_ylabel("Mean episode length")
axes[1].axhline(500, linestyle="--", label="Maximum return")
axes[1].axhline(random_score, linestyle=":", label="Random policy")

for ax in axes:
    ax.legend()
    ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig("bc_results.png", dpi=200)
plt.show()


# --------------------------------------------------------
# Discussion
# --------------------------------------------------------

# A lower training loss indicates better imitation of expert actions
# on the demonstration dataset.
#
# However, a lower loss does not necessarily lead to a higher
# cumulative reward during policy execution.
#
# Behavior Cloning is sensitive to distribution shift because
# the trained policy may visit states that were not represented
# in the expert demonstrations.


# The original expert achieves a lower imitation loss but provides
# worse control performance than the optimized expert.
#
# Its demonstrations may be easier to fit due to differences in
# the visited state distributions, although both expert policies
# have the same functional complexity.
#
# Therefore, a lower imitation loss does not necessarily imply
# a higher cumulative reward.