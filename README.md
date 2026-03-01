AI – CheeseHunter MDP

📌 About

This repository contains support code and algorithm implementations for the COMP3702 Assignment 2: CheeseHunter MDP. The project demonstrates how to model a Markov Decision Process (MDP) and solve it using Value Iteration (VI), Policy Iteration (PI), and Q-learning.

The environment is stochastic and fully observable, with traps, levers, and goal tiles. The agent learns or plans optimal strategies to reach the goal while minimising penalties from traps and actions.

Key highlights:

- Implementation of Value Iteration and Policy Iteration for planning with a known model.

- Q-learning for model-free reinforcement learning.

- Analysis of trapdoor probabilities, game-over penalties, and discount factors on policy decisions.

- Efficient environment handling with cached states, transitions, and valid actions.

This repository is ideal for studying classical AI planning vs. model-free RL in a controlled environment.

📁 Repository Structure

File / Folder	Description

- game_env.py	Simulates the CheeseHunter environment and movement rules.

- game_state.py	Represents states (agent positions, lever status).

- play_game.py	Interactive terminal game mode.

- solution.py	Starter template for implementing VI, PI, or Q-learning.

- tester.py	Automated test harness for algorithm evaluation.

- testcases/	Input files defining different environment layouts.

- Report.pdf	Detailed report with analysis, tables, and results.

- Spec.pdf	Assignment specification and requirements.

🧠 MDP Components

- States (S): Agent’s position on the grid; terminal states occur on goal or trap.

- Actions (A): walk left, walk right, jump, climb, drop, each with preconditions.

- Transition Function (T): Stochastic, includes ladder slips, jump offsets, trapdoor openings.

- Rewards (R): Action costs, trap penalties, goal rewards; used in Bellman updates.

The discount factor γ ensures convergence and balances short-term vs. long-term policy evaluation.

🛠 Algorithms Implemented
🔹 Value Iteration (VI)

- Uses synchronous Bellman backups across cached reachable states.

- Converges when the maximum value change ≤ EPSILON.

🔹 Policy Iteration (PI)

- In-place Gauss–Seidel policy evaluation.

- Greedy policy improvement with tie tolerance.

- Faster convergence than VI in practice, especially on large maps.

🔹 Q-learning

- Model-free RL with sampled trajectories.

- Learns optimal policy from experience rather than a known model.

- Confirms optimal policy scores on all testcases, though slower than VI for large maps.

🔹 Policy Behaviour Analysis

- Policies adapt to trapdoor probability (p_T) and game-over penalty (G).

- Low risk / low penalty → risky shortcuts preferred.

- Medium risk / high penalty → mixed strategy.

- High risk → safe detours dominate.

-Confirms Bellman optimality intuition: high expected penalty shifts policy toward safer paths.

📊 Performance Observations

Algorithm	Iterations	Time (s)	Notes

- VI	51–640	0.0001–0.461	Gradual propagation across state space

- PI	6–16	0.0003–0.052	Fewer iterations, slightly more per iteration

- QL	N/A	0.0006–0.013	Model-free; converges with sufficient episodes

- Observation: Model-based VI/PI converge faster than Q-learning but require a known environment model.

- Trade-off: Q-learning is slower but does not require transition knowledge.

🧠 Getting Started

- Interactive Play

- python play_game.py testcases/level_1.txt

- Running Algorithm Evaluation

- python tester.py [algorithm] [testcase_filename] [-v]

- [algorithm] can be vi, pi, or qlearning.

-v enables trajectory visualisation.

🎓 Learning Outcomes

By completing this project, you demonstrate proficiency in:

1. MDP Modelling & Analysis – Formulating state space, action space, transition dynamics, and reward functions for stochastic, fully observable environments.

2. Classical Planning Algorithms – Implementing Value Iteration and Policy Iteration to compute optimal policies, understanding convergence, and balancing computational efficiency with policy quality.

3. Reinforcement Learning – Applying Q-learning for model-free learning, exploring trade-offs between exploration, sample efficiency, and policy optimality.

4. Heuristic Design & Admissibility – Designing heuristics (if integrated with A*) that capture movement costs, lever order, and action overheads while ensuring admissibility in A* search.

5. Algorithm Evaluation & Experimentation – Measuring runtime, iteration count, convergence speed, and policy behaviour under varying trapdoor probabilities and penalties.

6. Decision-Making under Uncertainty – Analysing how stochastic outcomes and penalties influence optimal paths and risk-sensitive strategies.

7. Software Engineering Skills – Using state caching, precomputed valid actions, and outcome memoization to improve efficiency in AI simulations.

8. Reporting & Communication – Documenting methodology, results, and insights clearly, including tables, charts, and structured explanations suitable for academic or portfolio presentation.
