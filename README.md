# Markov Chain Sim

Stochastic process modeling project that uses a **Markov chain** to simulate
state transitions in a simple **supply chain logistics** system.

The model captures transitions between states like:

- `Normal Operation`
- `Supplier Delay`
- `Transport Disruption`
- `Recovery`

It then:

- simulates the chain over time
- estimates long-run state probabilities
- estimates expected daily cost
- visualizes how the probabilities of each state evolve

---

## Tech Stack

- **Python**
- **NumPy** – numerical computation, Markov transition matrix
- **Matplotlib** – plotting probability trajectories and simulation results

---

## Features

- Define supply chain states and a transition probability matrix
- Run Monte Carlo simulation over many days and many runs
- Estimate:
  - empirical state frequencies
  - expected daily cost
  - long-run (steady-state) probabilities via eigen decomposition
- Visualize:
  - probability of each state over time
  - a sample trajectory of simulated states

---
