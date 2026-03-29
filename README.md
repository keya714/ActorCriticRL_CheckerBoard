# 6x6 Custom Checkers Reinforcement Learning

This project details an experiment to train an Actor-Critic Reinforcement Learning agent to play a custom 6x6 Checkers game through self-play. The architecture leverages PyTorch for the deep learning models and follows the generic PettingZoo API for the multi-agent environment implementation.

## Project Structure

* **`mycheckersenv.py`**: The custom PettingZoo AEC (Agent Environment Cycle) Checkers environment.
* **`myagent.py`**: The neural network architecture, encapsulating the shared-weight Actor-Critic model.
* **`myrunner.py`**: The primary executable pipeline handling trajectory generation, reward discounting, optimization, and final evaluation.
* **`evaluation_output.txt`**: Auto-generated terminal representations of consecutive board states mimicking a sample evaluation run.

---

## 1. Environment Details (`mycheckersenv.py`)

The environment mimics standard Checkers mechanics modified for a smaller 6x6 grid. 

* **State Observation:** Sensed via 4 distinct 6x6 binary planes mapping the spatial coordinates of:
    1. `player_1` Men
    2. `player_1` Kings
    3. `player_2` Men
    4. `player_2` Kings
* **Action Space:** Scaled as a flattened 1D array of 1296 possibilities ($36$ starting squares $\times\ 36$ ending squares). 
* **Action Masking:** Not all 1296 moves are legally valid at any given turn. The environment computes absolute valid moves (including complex mandatory multi-jumps) and exposes a boolean `action_mask` corresponding to the 1296 action mappings. 
* **Wrappers:** Utilizing strict PettingZoo wrappers (`TerminateIllegalWrapper`), illegal actions immediately trigger a game-over sequence with a `-1` reward penalty, forcing rigorous RL rule-following.

## 2. Agent Architecture (`myagent.py`)

The agent is an **Actor-Critic (AC)** neural network optimized to process both the raw board states and the dynamic rule constraints.

* **Shared Base:** A Multi-Layer Perceptron (MLP) flattening the 4x6x6 observation tensor into two hidden layers of 256 neurons each with ReLU activations.
* **Actor Head:** Produces probability logits traversing the 1296 possible actions. Crucially, before sampling, the network processes the environment's `action_mask` to overwrite illegal move logits with `-inf`. The agent then safely selects movements via a `Categorical` distribution. 
* **Critic Head:** Calculates the expected return or State Value ($V(s)$) from the given board state.

## 3. Training & Evaluation Pipeline (`myrunner.py`)

The training regime centers on mutual improvement derived from **Self-Play**.

* **Data Collection:** On each episode, `player_1` and `player_2` execute moves sampled probabilistically by the identical, shared AC network. Trajectories (States, Masks, Actions, Log Probabilities, Values, and Rewards) are individually tracked per player.
* **Discounting Rewards:** Raw rewards are back-projected through the trajectory history using a standard discount factor ($\gamma = 0.99$).
* **Optimization (A2C Paradigm):**
    * **Advantage Calculation**: Analyzed as `Normalized Advantage = Returns - Critic Values`.
    * **Actor Loss**: Calculated using the policy gradient theorem `-(log_probs * advantage).mean()`.
    * **Critic Loss**: MSE (Mean Squared Error) computed between empirical returns and predicted values.
    * Gradients propagate backwards to update network weights simultaneously for both players per episode using the Adam optimizer (`lr=1e-3`).
* **Evaluation (`evaluate_agent`)**: At the terminus of the chosen epoch count, the script pivots to a deterministic evaluation mode (`torch.no_grad()`). It forces the network to execute greedily using `argmax` on the predicted logits and saves the progression of ANSI terminal board states sequentially to `evaluation_output.txt`.
