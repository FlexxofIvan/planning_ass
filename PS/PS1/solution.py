from __future__ import annotations

import heapq
from collections.abc import Callable
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import convolve2d

from utils import (
    plot_environment_3d,
    plotting_results_2d,
    plotting_results_3d,
)


class Node:
    def __init__(self, start_node: bool, edge_dict: dict[int, float]) -> None:
        self.dist_value = 0 if start_node else np.inf
        self.edge_dict = edge_dict
        self.neighbors = list(edge_dict.keys())
        self.visited = False
        self.parent_idx: int | None = None
    def update_dist_value(self, new_dist_value: float) -> None:
        self.dist_value = new_dist_value



class PlanAlgorithm:
    def __init__(
        self,
        start_idx: int,
        end_idx: int,
        nodes_list: list[Node],
        heuristic_func: Callable[[int], float] | None = None,
    ) -> None:
        self.start_idx = start_idx
        self.end_idx = end_idx
        self.nodes_list = nodes_list

        self.heuristic_func = heuristic_func or (lambda idx: 0)

        self.heap = [(self.heuristic_func(start_idx), start_idx)]

        self.path: list[int] = []
        self.shortest_distance = np.inf
        self.visited_count = 0

        for idx, node in enumerate(self.nodes_list):
            node.dist_value = 0 if idx == start_idx else np.inf
            node.visited = False
            node.parent_idx = None


    @staticmethod
    def compute_distance(
        current_node_distance: float,
        edge_weight: float,
        neighbor_node_distance: float
    ) -> float:
        return min(
            current_node_distance + edge_weight,
            neighbor_node_distance
        )

    
    def update_neighbors(self, node_idx: int) -> None:
        node = self.nodes_list[node_idx]
        node_dist = node.dist_value

        for neighbor_idx in node.neighbors:
            neighbor = self.nodes_list[neighbor_idx]

            if neighbor.visited:
                continue

            edge_weight = node.edge_dict[neighbor_idx]
            neighbor_dist = neighbor.dist_value

            new_distance = self.compute_distance(
                node_dist,
                edge_weight,
                neighbor_dist
            )

            if new_distance < neighbor_dist:
                neighbor.update_dist_value(new_distance)
                neighbor.parent_idx = node_idx

                priority = new_distance + self.heuristic_func(neighbor_idx)

                heapq.heappush(
                    self.heap,
                    (priority, neighbor_idx)
                )


    def reconstruct_path(self) -> list[int]:
        path = []
        current_idx = self.end_idx

        while current_idx is not None:
            path.append(current_idx)

            if current_idx == self.start_idx:
                break

            current_idx = self.nodes_list[current_idx].parent_idx

        path.reverse()
        return path

    
    def run(self) -> tuple[list[int], float]:
        while self.heap:
            _, node_idx = heapq.heappop(self.heap)
            node = self.nodes_list[node_idx]

            if node.visited:
                continue

            node.visited = True
            self.visited_count += 1

            if node_idx == self.end_idx:
                self.shortest_distance = node.dist_value
                self.path = self.reconstruct_path()
                return self.path, self.shortest_distance

            self.update_neighbors(node_idx)

        self.path = []
        self.shortest_distance = np.inf

        return self.path, self.shortest_distance


def solve_point_problem(
    environment: np.ndarray, output_dir: Path
) -> list[tuple[str, int, float]]:
    """Run Task 1 and save point_solve.gif."""
    start = (6, 6)
    goal = (85, 85)

    states = [tuple(map(int, state)) for state in np.argwhere(environment == 0)]
    state_to_idx = {state: idx for idx, state in enumerate(states)}
    actions = ((-1, 0), (1, 0), (0, -1), (0, 1))

    nodes = []
    for x, y in states:
        edges = {}
        for dx, dy in actions:
            neighbor = (x + dx, y + dy)
            if neighbor in state_to_idx:
                edges[state_to_idx[neighbor]] = 1
        nodes.append(Node(start_node=(x, y) == start, edge_dict=edges))

    start_idx = state_to_idx[start]
    goal_idx = state_to_idx[goal]


    def manhattan_distance(node_idx: int) -> float:
        x, y = states[node_idx]
        return abs(x - goal[0]) + abs(y - goal[1])

    print(f"Map: {environment.shape}; free states: {len(nodes)}")

    experiments = (
        ("Dijkstra", None),
        ("A* (h = 0)", lambda idx: 0),
        ("A* (L1)", manhattan_distance),
    )
    results = []
    plans = {}

    for name, heuristic in experiments:
        planner = PlanAlgorithm(start_idx, goal_idx, nodes, heuristic)
        path_indices, cost = planner.run()
        if not path_indices:
            raise RuntimeError(f"{name}: goal is unreachable")
        plan = [states[idx] for idx in path_indices]
        plans[name] = plan
        results.append((name, planner.visited_count, cost))

    baseline_visited = results[0][1]
    table = [
        "| Algorithm | Visited states | Final cost | Visited / Dijkstra |",
        "|:---|---:|---:|---:|",
    ]
    for name, visited, cost in results:
        table.append(
            f"| {name} | {visited} | {cost:g} | {visited / baseline_visited:.1%} |"
        )
    print("\n".join(table))

    astar_visited = results[2][1]
    print(
        f"Dijkstra and A* with h = 0 give identical results. L1 visits "
        f"{baseline_visited - astar_visited} fewer states "
        f"({1 - astar_visited / baseline_visited:.1%}), with the same optimal cost "
        f"of {results[2][2]:g}. Manhattan distance is admissible and consistent: "
        "each move changes one coordinate by one, and obstacles can only add steps. "
        "Visited counts also depend on tie-breaking."
    )


    fig, axes = plt.subplots(1, 3, figsize=(15, 5), constrained_layout=True)
    for ax, (name, visited, cost) in zip(axes, results):
        path = np.asarray(plans[name])
        ax.imshow(environment, cmap="gray_r", vmin=0, vmax=1)
        ax.plot(path[:, 1], path[:, 0], color="tab:blue", linewidth=2)
        ax.scatter(start[1], start[0], c="tab:green", s=45, label="Start")
        ax.scatter(goal[1], goal[0], c="tab:red", s=45, label="Goal")
        ax.set_title(f"{name}\nVisited: {visited}; cost: {cost:g}")
        ax.set_xlabel("y (column)")
        ax.set_ylabel("x (row)")
        ax.legend(loc="lower left")
    plt.show()

    with plt.rc_context({"animation.writer": "pillow"}):
        plotting_results_2d(
            environment,
            plans["A* (L1)"],
            save_path=str(output_dir / "point_solve.gif"),
        )
    plt.close("all")
    return results


def build_configuration_space(env_arr: np.ndarray, rod_arr: np.ndarray) -> np.ndarray:
    """Plot Task 2 figures and return True for collision-free configurations."""
    angles = (0, 45, 90, 135)
    fig, axes = plt.subplots(1, 5, figsize=(15, 3), constrained_layout=True)
    axes[0].imshow(env_arr, cmap="gray_r", vmin=0, vmax=1)
    axes[0].set_title("Workspace")
    for theta, ax in enumerate(axes[1:]):
        ax.imshow(rod_arr[:, :, theta], cmap="gray_r", vmin=0, vmax=1)
        ax.set_title(f"Rod: {angles[theta]} degrees")
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    plt.show()

    plt.figure()
    image = plot_environment_3d(env_arr, rod_arr, (6, 6, 2))
    plt.imshow(image)
    plt.title("Valid configuration: (6, 6, 2), 90 degrees")
    plt.xlabel("y (column)")
    plt.ylabel("x (row)")
    plt.show()

    overlap_arr = np.zeros((*env_arr.shape, rod_arr.shape[2]), dtype=bool)
    for theta in range(rod_arr.shape[2]):
        overlap = convolve2d(
            env_arr,
            rod_arr[:, :, theta],
            mode="same",
            boundary="fill",
            fillvalue=1,
        )
        overlap_arr[:, :, theta] = overlap == 0

    fig, axes = plt.subplots(1, 4, figsize=(14, 4), constrained_layout=True)
    for theta, ax in enumerate(axes):
        ax.imshow(overlap_arr[:, :, theta], cmap="gray", vmin=0, vmax=1)
        ax.set_title(f"{angles[theta]} degrees")
        ax.set_xlabel("y (column)")
        ax.set_ylabel("x (row)")
    fig.suptitle("C-space slices: white = free, black = forbidden")
    plt.show()
    plt.close("all")
    return overlap_arr


def solve_rod_problem(
    env_arr: np.ndarray,
    rod_arr: np.ndarray,
    overlap_arr: np.ndarray,
    results: list[tuple[str, int, float]],
    output_dir: Path,
) -> None:
    """Run Task 3 and save rod_solve.gif using discrete rotation actions."""
    accessible_idxs = np.argwhere(overlap_arr)
    states_3d = [tuple(map(int, state)) for state in accessible_idxs]
    state_to_idx_3d = {state: idx for idx, state in enumerate(states_3d)}
    start_3d = (6, 6, 2)
    goal_3d = (85, 85, 0)
    n_orientations = rod_arr.shape[2]

    nodes_3d = []
    for x, y, theta in states_3d:
        candidates = [
            (x - 1, y, theta),
            (x + 1, y, theta),
            (x, y - 1, theta),
            (x, y + 1, theta),
            (x, y, (theta - 1) % n_orientations),
            (x, y, (theta + 1) % n_orientations),
        ]
        edges = {
            state_to_idx_3d[neighbor]: 1
            for neighbor in candidates
            if neighbor in state_to_idx_3d
        }
        nodes_3d.append(Node(start_node=(x, y, theta) == start_3d, edge_dict=edges))

    start_idx_3d = state_to_idx_3d[start_3d]
    goal_idx_3d = state_to_idx_3d[goal_3d]
    
    print(f"C-space: {overlap_arr.shape}; free states: {len(nodes_3d)}")
    print(f"Start index: {start_idx_3d}; goal index: {goal_idx_3d}")

    def manhattan_distance_3d(node_idx: int) -> float:
        x, y, _ = states_3d[node_idx]
        return abs(x - goal_3d[0]) + abs(y - goal_3d[1])

    def position_orientation_distance(node_idx: int) -> float:
        _, _, theta = states_3d[node_idx]
        delta = abs(theta - goal_3d[2])
        rotations = min(delta, n_orientations - delta)
        return manhattan_distance_3d(node_idx) + rotations

    experiments_3d = (
        ("Dijkstra (h = 0)", None),
        ("A* (L1)", manhattan_distance_3d),
        ("A* (L1 + rotations)", position_orientation_distance),
    )
    results_3d = []
    plans_3d = {}

    for name, heuristic in experiments_3d:
        planner_3d = PlanAlgorithm(
            start_idx_3d, goal_idx_3d, nodes_3d, heuristic
        )
        path_indices, cost = planner_3d.run()
        if not path_indices:
            raise RuntimeError(f"{name}: goal is unreachable")
        plan = [states_3d[idx] for idx in path_indices]
        plans_3d[name] = plan
        results_3d.append((name, planner_3d.visited_count, cost))

    table_3d = [
        "| Algorithm | Visited states | Final cost | Visited / Dijkstra |",
        "|:---|---:|---:|---:|",
    ]
    for name, visited, cost in results_3d:
        table_3d.append(
            f"| {name} | {visited} | {cost:g} | {visited / results_3d[0][1]:.1%} |"
        )
    print("\n".join(table_3d))
    print(
        f"Compared with Dijkstra, L1 reduces visits by "
        f"{1 - results_3d[1][1] / results_3d[0][1]:.1%}; adding orientation reduces "
        f"them by {1 - results_3d[2][1] / results_3d[0][1]:.1%}. All three costs are "
        f"{results_3d[0][2]:g}. Orientation makes the lower bound more informative, "
        "although many states still have equal priorities. "
        f"In Task 1, L1 reduced visits by {1 - results[2][1] / results[0][1]:.1%}. "
        f"The rod costs {results_3d[0][2]:g} actions versus {results[0][2]:g} for "
        "the point robot: its footprint restricts routes, and rotations add actions."
    )

    with plt.rc_context({"animation.writer": "pillow"}):
        plotting_results_3d(
            env_arr,
            rod_arr,
            plans_3d["A* (L1 + rotations)"],
            save_path=str(output_dir / "rod_solve.gif"),
        )
    plt.close("all")


def main() -> None:
    output_dir = Path(__file__).resolve().parent

    with np.load(output_dir / "data_ps1.npz") as data:
        environment = data["environment"]
        rod = data["rod"]

    print("Task 1: Dijkstra and A* in 2D")
    point_results = solve_point_problem(environment, output_dir)

    print("\nTask 2: Configuration space")
    free_configurations = build_configuration_space(environment, rod)

    print("\nTask 3: Planning with orientation")
    solve_rod_problem(environment, rod, free_configurations, point_results, output_dir)


if __name__ == "__main__":
    main()
