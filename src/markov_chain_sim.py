import os
from dataclasses import dataclass
from typing import List, Dict

import numpy as np
import matplotlib.pyplot as plt


# -----------------------------
# Configuration
# -----------------------------

# Supply chain states
STATES: List[str] = [
    "Normal Operation",
    "Supplier Delay",
    "Transport Disruption",
    "Recovery",
]

# Index lookup for state names
STATE_INDEX: Dict[str, int] = {name: i for i, name in enumerate(STATES)}

# Transition probability matrix (rows = current state, cols = next state)
# Each row must sum to 1.0
TRANSITION_MATRIX = np.array([
    # To:      Normal   Supplier  Transport  Recovery
    [0.80,     0.10,    0.05,     0.05],    # From Normal Operation
    [0.20,     0.60,    0.10,     0.10],    # From Supplier Delay
    [0.15,     0.15,    0.55,     0.15],    # From Transport Disruption
    [0.70,     0.10,    0.05,     0.15],    # From Recovery
], dtype=float)

# Cost per day in each state (arbitrary units: e.g. $ lost per day)
STATE_COSTS = np.array([
    1_000,   # Normal Operation - base operating cost
    5_000,   # Supplier Delay    - more expensive
    8_000,   # Transport Disruption - very expensive
    3_000,   # Recovery
], dtype=float)

N_DAYS = 365              # days per simulation run
N_RUNS = 1_000            # number of Monte Carlo runs
INITIAL_STATE = "Normal Operation"

OUTPUT_DIR = "outputs"


@dataclass
class SimulationResults:
    state_counts: np.ndarray          # shape (n_states,)
    trajectory_example: np.ndarray    # shape (N_DAYS,) - one sample path
    avg_state_prob_over_time: np.ndarray  # shape (N_DAYS, n_states)


# -----------------------------
# Utility functions
# -----------------------------

def ensure_output_dir(path: str) -> None:
    if not os.path.exists(path):
        os.makedirs(path)


def simulate_markov_chain(
    transition_matrix: np.ndarray,
    initial_state_index: int,
    n_days: int,
    n_runs: int
) -> SimulationResults:
    """
    Simulate a Markov chain using Monte Carlo and collect statistics.

    Returns:
        SimulationResults with:
        - state_counts: total counts for each state across all runs & days
        - trajectory_example: a single simulated path (for plotting)
        - avg_state_prob_over_time: average probability of each state per day
    """
    n_states = transition_matrix.shape[0]

    # Count how many times each state is visited (over all runs & days)
    state_counts = np.zeros(n_states, dtype=np.int64)

    # Track one example trajectory (just the first run)
    example_traj = np.zeros(n_days, dtype=int)

    # For averaging probabilities over time across runs
    # shape: (n_runs, n_days, n_states)
    indicator = np.zeros((n_runs, n_days, n_states), dtype=float)

    rng = np.random.default_rng(seed=42)

    for run in range(n_runs):
        current_state = initial_state_index

        for day in range(n_days):
            # record
            state_counts[current_state] += 1
            indicator[run, day, current_state] = 1.0

            if run == 0:
                example_traj[day] = current_state

            # sample next state
            probs = transition_matrix[current_state]
            current_state = rng.choice(n_states, p=probs)

    # average state probabilities over runs for each day
    avg_state_prob_over_time = indicator.mean(axis=0)

    return SimulationResults(
        state_counts=state_counts,
        trajectory_example=example_traj,
        avg_state_prob_over_time=avg_state_prob_over_time,
    )


def compute_expected_cost(state_probs: np.ndarray, state_costs: np.ndarray) -> float:
    """
    Given probabilities for each state and costs, compute expected cost.

    state_probs: shape (n_states,)
    state_costs: shape (n_states,)
    """
    return float(np.dot(state_probs, state_costs))


def compute_steady_state(transition_matrix: np.ndarray) -> np.ndarray:
    """
    Compute the stationary distribution (steady-state) of a Markov chain
    by finding the eigenvector associated with eigenvalue 1.

    Returns:
        steady_state_probs: shape (n_states,), sums to 1.
    """
    eigvals, eigvecs = np.linalg.eig(transition_matrix.T)
    # Find eigenvalue closest to 1
    idx = np.argmin(np.abs(eigvals - 1.0))
    steady_state = np.real(eigvecs[:, idx])
    # Normalize to get probabilities
    steady_state = steady_state / steady_state.sum()
    steady_state = np.maximum(steady_state, 0)  # avoid tiny negatives
    steady_state = steady_state / steady_state.sum()
    return steady_state


# -----------------------------
# Plotting functions
# -----------------------------

def plot_state_probabilities_over_time(
    avg_state_prob_over_time: np.ndarray,
    states: List[str],
    out_path: str
) -> None:
    """
    Plot average probability of each state as a function of time (day).
    """
    n_days, n_states = avg_state_prob_over_time.shape

    plt.figure(figsize=(10, 5))

    days = np.arange(1, n_days + 1)

    for i in range(n_states):
        plt.plot(days, avg_state_prob_over_time[:, i], label=states[i])

    plt.xlabel("Day")
    plt.ylabel("Probability")
    plt.title("Average State Probabilities Over Time (Monte Carlo)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def plot_sample_trajectory(
    trajectory: np.ndarray,
    states: List[str],
    out_path: str
) -> None:
    """
    Plot a single sample path (sequence of states over time).
    """
    n_days = len(trajectory)
    days = np.arange(1, n_days + 1)

    plt.figure(figsize=(10, 3))

    plt.step(days, trajectory, where="post")
    plt.yticks(range(len(states)), states)
    plt.xlabel("Day")
    plt.ylabel("State")
    plt.title("Sample Supply Chain State Trajectory")
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


# -----------------------------
# Main
# -----------------------------

def main() -> None:
    print("=== Markov Chain Sim: Supply Chain Logistics ===")

    ensure_output_dir(OUTPUT_DIR)

    initial_idx = STATE_INDEX[INITIAL_STATE]

    print(f"States: {STATES}")
    print(f"Initial state: {INITIAL_STATE}")
    print(f"Simulating {N_RUNS} runs, {N_DAYS} days each...")

    results = simulate_markov_chain(
        TRANSITION_MATRIX,
        initial_state_index=initial_idx,
        n_days=N_DAYS,
        n_runs=N_RUNS,
    )

    total_visits = results.state_counts.sum()
    empirical_probs = results.state_counts / total_visits

    print("\nEmpirical state probabilities from simulation:")
    for state, p in zip(STATES, empirical_probs):
        print(f"  {state:20s}: {p:.4f}")

    # Expected cost from empirical distribution
    empirical_cost = compute_expected_cost(empirical_probs, STATE_COSTS)
    print(f"\nEstimated expected daily cost (empirical): {empirical_cost:,.2f}")

    # Analytical steady-state distribution
    steady_state = compute_steady_state(TRANSITION_MATRIX)
    print("\nAnalytical steady-state probabilities:")
    for state, p in zip(STATES, steady_state):
        print(f"  {state:20s}: {p:.4f}")

    steady_cost = compute_expected_cost(steady_state, STATE_COSTS)
    print(f"\nEstimated expected daily cost (steady-state): {steady_cost:,.2f}")

    # Plots
    prob_plot_path = os.path.join(OUTPUT_DIR, "state_probabilities_over_time.png")
    traj_plot_path = os.path.join(OUTPUT_DIR, "sample_state_trajectory.png")

    plot_state_probabilities_over_time(
        results.avg_state_prob_over_time,
        STATES,
        prob_plot_path,
    )

    plot_sample_trajectory(
        results.trajectory_example,
        STATES,
        traj_plot_path,
    )

    print(f"\nSaved probability plot to: {prob_plot_path}")
    print(f"Saved trajectory plot to: {traj_plot_path}")
    print("\nDone.")


if __name__ == "__main__":
    main()
