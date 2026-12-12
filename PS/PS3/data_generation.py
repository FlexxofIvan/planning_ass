import numpy as np
import gymnasium as gym
import torch
import tqdm, os
from policy import expert_policy

def collect_expert_data(env_name='CartPole-v1', episodes=100, max_steps=200):
    env = gym.make(env_name)
    states, actions = [], []
    # Documentation at https://gymnasium.farama.org/api/env/
    for ep in tqdm.tqdm(range(episodes), desc='Collecting demos'):
        obs, _ = env.reset()
        for t in range(max_steps):
            a = expert_policy(obs)
            states.append(obs)
            actions.append(a)
            obs, reward, terminated, truncated, _ = env.step(a)
            if terminated or truncated:
                break
    env.close()
    return np.array(states, dtype=np.float32), np.array(actions, dtype=np.int64)


def collect_original_data(episodes, max_steps=200):
    """Demonstrations of the original controller, before Task 1 tuning."""
    gains = np.array([-2.0, -2.0, 12.0, 3.0])
    env = gym.make("CartPole-v1")
    states, actions = [], []

    for _ in range(episodes):
        state, _ = env.reset()
        for _ in range(max_steps):
            action = int(np.dot(gains, state) > 0)
            states.append(state)
            actions.append(action)
            state, _, terminated, truncated, _ = env.step(action)
            if terminated or truncated:
                break

    env.close()
    return np.array(states, dtype=np.float32), np.array(actions, dtype=np.int64)


collectors = {"original": collect_original_data, "optimized": collect_expert_data}


def collect_dagger_data(policy, env_name='CartPole-v1', episodes=2,
                        max_steps=500, expert=expert_policy):
    """Roll out the learner and label its visited states with the expert."""
    env = gym.make(env_name)
    policy.eval()
    device = next(policy.parameters()).device
    states, actions = [], []
    try:
        for _ in range(episodes):
            state, _ = env.reset()
            for _ in range(max_steps):
                with torch.no_grad():
                    logits = policy(torch.as_tensor(state, device=device).float().unsqueeze(0))
                    learner_action = int(logits.item() > 0)
                expert_action = expert(state)
                states.append(state.copy())
                actions.append(expert_action)
                state, _, terminated, truncated, _ = env.step(learner_action)
                if terminated or truncated:
                    break
    finally:
        env.close()
    return np.array(states, dtype=np.float32), np.array(actions, dtype=np.int64)
