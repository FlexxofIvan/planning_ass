import gymnasium as gym
import numpy as np
import visualize

from policy import expert_policy
from visualize import record_expert_episode

# --------------------------------------------------------
# A
#
# The state space is a four-dimensional continuous space:
# x         - cart position (m)
# x_dot     - cart velocity (m/s)
# theta     - pole angle (rad)
# theta_dot - pole angular velocity (rad/s)
#
# The observation space is bounded for cart position and pole angle,
# while cart velocity and pole angular velocity are unbounded.

env = gym.make("CartPole-v1")

print(env.observation_space)
print(env.observation_space.low)
print(env.observation_space.high)
print(env.observation_space.shape)

#
# B
#
# The action space is discrete and contains two possible actions:
# 0 - apply a force to the left.
# 1 - apply a force to the right.
# The magnitude of the applied force is fixed.

print(env.action_space)
print(env.action_space.n)

env.close()

#
# C
#
# A feedback-based planner defines an action for every state of the system.
# Unlike open-loop planning, the action is computed at each time step using
# the current state.
#
# The proposed expert policy is a linear state-feedback controller:
#
#     u_t = -k^T (s_t - s_G),
#
# where s_t = (x, x_dot, theta, theta_dot)^T is the current state,
# s_G = (0, 0, 0, 0)^T is the desired equilibrium state,
# and k is a vector of feedback gains.
#
# This policy is motivated by the attractive potential field approach
# discussed in L06. Consider a quadratic potential function:
#
#     phi(s) = 0.5 * ||s - s_G||^2.
#
# Its negative gradient points towards the desired state:
#
#     -grad(phi(s)) = -(s - s_G).
#
# This principle is closely related to a proportional controller,
# whose control signal is proportional to the state error.
#
# In CartPole, the feedback gains determine how the cart position,
# cart velocity, pole angle and angular velocity contribute to
# the control signal.
#
# Since the environment has a discrete action space, the continuous
# control signal must be converted into one of the two available actions.
#
# Unlike the free-motion system considered in the potential field example,
# CartPole has nonlinear dynamics and a restricted action space.
# Therefore, the proposed controller is motivated by the potential
# field approach.

# --------------------------------------------------------
# D
# --------------------------------------------------------

# Visualize the expert policy
video_steps = 5000
visualize.expert_policy = lambda state: int(np.dot([-2.0, -2.0, 12.0, 3.0], state) > 0)

record_expert_episode(
    env_name="CartPole-v1",
    video_folder="videos/expert",
    max_steps=video_steps,
)

# Evaluate the expert on 100 different initial states
env = gym.make("CartPole-v1")
num_episodes = 100
returns = []

for seed in range(num_episodes):
    state, _ = env.reset(seed=seed)
    total_reward = 0.0

    while True:
        action = visualize.expert_policy(state)
        state, reward, terminated, truncated, _ = env.step(action)

        total_reward += reward

        if terminated or truncated:
            break

    returns.append(total_reward)

env.close()

returns = np.array(returns)

print(f"Mean return: {returns.mean():.2f}")
print(f"Std return: {returns.std():.2f}")
print(f"Min return: {returns.min():.2f}")
print(f"Max return: {returns.max():.2f}")
print(f"Success rate: {100 * (returns == 500).mean():.2f}%")


#Not optimal, we may try to find best k values to improve the performance of the expert policy, possible approaches are grid search or Bayesian algorithms, also we may use Cross entropy method


def evaluate(env, gains, seeds):
    returns = []

    for seed in seeds:
        state, _ = env.reset(seed=int(seed))
        total_reward = 0.0

        while True:
            action = int(np.dot(gains, state) > 0)

            state, reward, terminated, truncated, _ = env.step(action)
            total_reward += reward

            if terminated or truncated:
                break

        returns.append(total_reward)

    return np.mean(returns)


def cem(
    env,
    mean,
    std,
    iterations=20,
    population_size=64,
    elite_fraction=0.2,
    num_episodes=10,
    seed=42,
):
    rng = np.random.default_rng(seed)

    mean = np.array(mean, dtype=float)
    std = np.array(std, dtype=float)

    num_elites = max(1, int(population_size * elite_fraction))
    seeds = np.arange(num_episodes)

    best_gains = mean.copy()
    best_score = evaluate(env, best_gains, seeds)

    for iteration in range(iterations):
        candidates = rng.normal(
            loc=mean,
            scale=std,
            size=(population_size, len(mean)),
        )

        scores = np.array([
            evaluate(env, gains, seeds)
            for gains in candidates
        ])

        elite_indices = np.argsort(scores)[-num_elites:]
        elites = candidates[elite_indices]

        mean = elites.mean(axis=0)
        std = np.maximum(elites.std(axis=0), 0.01)

        best_idx = scores.argmax()

        if scores[best_idx] > best_score:
            best_score = scores[best_idx]
            best_gains = candidates[best_idx].copy()

        print(
            f"Iteration {iteration + 1:02d} | "
            f"Population: {scores.mean():.2f} | "
            f"Elite: {scores[elite_indices].mean():.2f} | "
            f"Best: {best_score:.2f}"
        )

        if best_score == 500:
            break

    return best_gains


env = gym.make("CartPole-v1")

initial_gains = np.array([-2.0, -2.0, 12.0, 3.0])
initial_std = np.array([0.5, 0.5, 3.0, 1.0])

best_gains = cem(
    env=env,
    mean=initial_gains,
    std=initial_std,
)

print("Original gains:", initial_gains)
print("Optimized gains:", best_gains)

# Evaluation on unseen initial states
test_seeds = np.arange(100, 200)

original_score = evaluate(env, initial_gains, test_seeds)
optimized_score = evaluate(env, best_gains, test_seeds)

print(f"Original test return: {original_score:.2f}")
print(f"Optimized test return: {optimized_score:.2f}")

env.close()

# --------------------------------------------------------
# Visualize result
# --------------------------------------------------------

visualize.expert_policy = lambda state: int(np.dot(best_gains, state) > 0)

record_expert_episode(
    env_name="CartPole-v1",
    video_folder="videos/optimized_expert",
    max_steps=video_steps,
)

# The original expert policy is not close to optimal.
# Its average return on 100 test episodes is 206.74,
# while the maximum possible return is 500.
#
# To improve the expert policy, the feedback gains are optimized
# using the Cross-Entropy Method (CEM).
#
# At each iteration, candidate gain vectors are sampled from
# a Gaussian distribution. The best-performing candidates
# are selected to update its mean and standard deviation.
#
# After 7 iterations, the following gains are obtained:
#
# Original:  [-2.0, -2.0, 12.0, 3.0]
# Optimized: [-0.16871127, -0.44902978, 16.51995843, 5.56281162]
#
# On 100 unseen test seeds, the average return increases
# from 206.74 to 496.85, achieving 99.37% of the maximum
# possible return.
#
# Although the optimized expert policy achieves a higher reward,
# this does not necessarily imply that it is the best possible
# controller in terms of robustness and generalization.
#
# During the recorded demonstration, the system visits a relatively
# narrow region of the state space. This suggests that the controller
# may perform poorly under covariate shift, which is likely to occur
# in real-world applications.
#
# This assumption cannot be confirmed without a more detailed analysis
# of the state distribution covered during optimization and additional
# experiments under distribution shift. Nevertheless, the observed
# behavior raises concerns about the robustness of the selected gains.
