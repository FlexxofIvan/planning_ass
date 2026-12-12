import numpy as np
import torch
from torch import nn


def train_bc(policy, states, actions, epochs=30, batch_size=64, lr=1e-3):
    """Fit binary action logits using float labels of shape (N, 1)."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    policy = policy.to(device)
    opt = torch.optim.Adam(policy.parameters(), lr=lr)
    criterion = nn.BCEWithLogitsLoss()

    dataset = torch.utils.data.TensorDataset(
        torch.as_tensor(states, dtype=torch.float32),
        torch.as_tensor(actions, dtype=torch.float32).reshape(-1, 1))
    if len(dataset) == 0:
        raise ValueError('Behavior cloning requires at least one demonstration.')
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size,
                                         shuffle=True)

    for epoch in range(1, epochs+1):
        policy.train()     # PyTorch sets the training configuration (dropout, norm, etc)
        epoch_loss = 0.0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            logits = policy(xb)
            loss = criterion(logits, yb)
            opt.zero_grad()    # PyTorh clear the gradients
            loss.backward()    # PyTorch computes the gradients of the loss with respect to every parameter that has requires_grad=True
            opt.step()         # Update parameters
            epoch_loss += loss.item() * xb.size(0)
        mean_loss = epoch_loss / len(dataset)
        print(f'Epoch {epoch:02d} - loss: {mean_loss:.4f}')
    return policy



# Used for Dagger
import gymnasium as gym
from data_generation import collect_dagger_data, expert_policy
from eval import evaluate_policy
from policy import Net_IL


def train_dagger(model, states, actions, env_name='CartPole-v1', iterations=2, episodes_per_iter= 2, max_steps=500, batch_size=64, epochs=30,lr=1e-3,
                 expert=expert_policy, history=None):
    """Refine an initialized BC model; optional history tracks DAgger updates only."""
    optimizer_steps = 0
    for iteration in range(1, iterations + 1):
        new_states, new_actions = collect_dagger_data(
            model, env_name=env_name, episodes=episodes_per_iter,
            max_steps=max_steps, expert=expert,
        )
        states = np.concatenate((states, new_states))
        actions = np.concatenate((actions, new_actions))
        model = train_bc(model, states, actions, epochs=epochs,
                         batch_size=batch_size, lr=lr)
        model.cpu()
        score = evaluate_policy(model, env_name=env_name, episodes=30)
        optimizer_steps += epochs * ((len(states) + batch_size - 1) // batch_size)
        row = {
            'iteration': iteration, 'mean_return': score, 'pairs': len(states),
            'collected_episodes': iteration * episodes_per_iter,
            'training_epochs': iteration * epochs, 'optimizer_steps': optimizer_steps,
        }
        if history is not None:
            history.append(row)
        print(f'DAgger: {row}')
    return model
