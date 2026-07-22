# Cheese Hunter MDP Solver

Cheese Hunter is a compact planning lab for a stochastic grid world. The agent must reach a goal while accounting for action costs, collision penalties, uncertain movement, ladders, trapdoors, and terminal hazards.

<p align="center">
  <img src="gui_assets/player_mouse.png" alt="Cheese Hunter mouse agent" width="120">
  <span>&nbsp;&nbsp;&nbsp;plans through uncertainty&nbsp;&nbsp;&nbsp;→&nbsp;&nbsp;&nbsp;</span>
  <img src="gui_assets/goal_cheese.png" alt="Cheese Hunter goal" width="120">
</p>

This repository implements and compares two model-based planning strategies:

- **Value Iteration** with in-place Bellman updates and an epsilon convergence threshold.
- **Policy Iteration** with iterative policy evaluation and greedy improvement.

## What I implemented

The planning logic in `solver.py` includes:

- breadth-first enumeration of reachable states
- cached valid actions and transition outcomes
- expected-return Bellman backups over stochastic transitions
- stable tie-breaking for deterministic policies
- distance-aware state ordering for faster value propagation
- iterative policy evaluation and improvement

The environment, visualizer, reference dynamics, and level files originated from an educational support-code package. They are retained so the planning implementation can be run and evaluated; the solver itself is the main original contribution in this repository.

## Planning loop

```mermaid
flowchart LR
    A["Enumerate reachable states"] --> B["Cache actions and transitions"]
    B --> C["Evaluate expected returns"]
    C --> D["Update values or policy"]
    D --> E{"Converged?"}
    E -- "No" --> C
    E -- "Yes" --> F["Execute the policy"]
```

## Results

Representative measurements from the included levels showed Policy Iteration reaching a stable policy in fewer sweeps than Value Iteration:

| Level size | Value Iteration | Policy Iteration | Approx. total time, VI | Approx. total time, PI |
| --- | ---: | ---: | ---: | ---: |
| Small | 51 sweeps | 6 policy iterations / 18 evaluation sweeps | 0.006 s | 0.002 s |
| Medium | 640 sweeps | 15 policy iterations / 45 evaluation sweeps | 0.461 s | 0.031 s |
| Large | 443 sweeps | 16 policy iterations / 48 evaluation sweeps | 0.465 s | 0.052 s |

These are local reference measurements, not universal benchmarks. Runtime depends on hardware and Python version.

## Run the solver

The core planners use only the Python standard library. Python 3.10 or newer is recommended.

```powershell
python benchmark.py vi testcases/level_1.txt
python benchmark.py pi testcases/level_1.txt
```

Add `-v` to visualize the first evaluated trajectory:

```powershell
python benchmark.py pi testcases/level_3.txt -v
```

You can also explore a level manually:

```powershell
python play_game.py testcases/level_1.txt
```

## Project structure

```text
solver.py          Value Iteration and Policy Iteration
benchmark.py       convergence and policy evaluator
game_env.py        stochastic environment interface
game_state.py      state representation
control/           reference environment used by the evaluator
gui.py             Tkinter visualization
play_game.py       manual environment runner
testcases/         five example levels
gui_assets/        visualization sprites
```

## Key takeaway

Value Iteration is direct and predictable, but it may require many full state-space sweeps. Policy Iteration spends more work evaluating each policy and then converges in far fewer outer iterations. Caching transitions and restricting planning to reachable states materially reduce the cost of both approaches.

## Attribution

The Cheese Hunter environment and evaluator scaffold were supplied as educational support code. This portfolio version removes submission material and personal identifiers while keeping that provenance explicit. Algorithm references include Sutton and Barto's *Reinforcement Learning: An Introduction* and standard treatments of Markov decision processes and dynamic programming.
