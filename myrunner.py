import torch
import torch.optim as optim
import numpy as np
import sys
from contextlib import redirect_stdout
from mycheckersenv import env as CheckersEnv
from myagent import ActorCritic

def discount_rewards(rewards, gamma=0.99):
    discounted_r = np.zeros_like(rewards, dtype=np.float32)
    running_add = 0
    for t in reversed(range(0, len(rewards))):
        running_add = running_add * gamma + rewards[t]
        discounted_r[t] = running_add
    return discounted_r

def evaluate_agent(agent, device, filename="evaluation_output.txt"):
    print("\n" + "="*40)
    print(f"Evaluating trained agent and saving output to {filename}...")
    
    with open(filename, 'w') as f:
        with redirect_stdout(f):
            print("="*40)
            print("Evaluating trained agent...")
            env = CheckersEnv(render_mode="ansi")
            env.reset()
            try:
                env.unwrapped.render()
            except:
                pass
            
            cumulative_rewards = {"player_1": 0.0, "player_2": 0.0}
            
            for p_agent in env.agent_iter():
                observation, reward, termination, truncation, info = env.last()
                cumulative_rewards[p_agent] += reward
                
                if termination or truncation:
                    action = None
                else:
                    obs = observation["observation"].flatten()
                    mask = observation["action_mask"]
                    
                    if mask.sum() == 0:
                        action = 0
                    else:
                        state_t = torch.FloatTensor(obs).unsqueeze(0).to(device)
                        mask_t = torch.FloatTensor(mask).unsqueeze(0).to(device)
                        with torch.no_grad():
                            logits, _ = agent(state_t)
                            masked_logits = logits.masked_fill(mask_t == 0.0, -float('inf'))
                            action = torch.argmax(masked_logits, dim=-1).item()
                
                env.step(action)
                
                if action is not None:
                    print(f"\n{p_agent} took action {action}")
                    try:
                        env.unwrapped.render()
                    except:
                        pass

            print("\nFinal Cumulative Rewards:")
            print(f"Player 1: {cumulative_rewards['player_1']}")
            print(f"Player 2: {cumulative_rewards['player_2']}")
            print("="*40 + "\n")

def run_self_play(num_episodes=100):
    print(f"Starting Self-Play for {num_episodes} episodes...")
    env = CheckersEnv(render_mode="ansi")
    agent = ActorCritic()
    optimizer = optim.Adam(agent.parameters(), lr=1e-3)
    
    device = torch.device("cpu")
    agent.to(device)

    for episode in range(num_episodes):
        env.reset()
        
        # Track trajectories separately for both players
        memory = {
            "player_1": {"states": [], "masks": [], "actions": [], "log_probs": [], "values": [], "rewards": []},
            "player_2": {"states": [], "masks": [], "actions": [], "log_probs": [], "values": [], "rewards": []}
        }
        
        for p_agent in env.agent_iter():
            observation, reward, termination, truncation, info = env.last()
            
            # The reward received HERE is the reward acquired from the LAST action this agent took.
            # We append it so it matches up index-wise with the previous action stored.
            if len(memory[p_agent]["actions"]) > len(memory[p_agent]["rewards"]):
                memory[p_agent]["rewards"].append(reward)
            
            if termination or truncation:
                action = None
            else:
                obs = observation["observation"].flatten()
                mask = observation["action_mask"]
                
                if mask.sum() == 0:
                    print(f"Warning: Mask for {p_agent} is empty, but we are not terminated!")
                    action = 0  # Dummy action, will trigger illegal move wrapper
                else:
                    state_t = torch.FloatTensor(obs).unsqueeze(0).to(device)
                    mask_t = torch.FloatTensor(mask).unsqueeze(0).to(device)
                    
                    # Forward pass
                    action_idx, log_prob, entropy, value = agent.get_action_and_value(state_t, mask_t)
                    
                    memory[p_agent]["states"].append(state_t)
                    memory[p_agent]["masks"].append(mask_t)
                    memory[p_agent]["actions"].append(action_idx)
                    memory[p_agent]["log_probs"].append(log_prob)
                    memory[p_agent]["values"].append(value)
                    
                    action = action_idx.item()
                
            env.step(action)
            
        # Optimization step after episode ends
        optimizer.zero_grad()
        
        episode_loss = 0
        for p_name in ["player_1", "player_2"]:
            p_mem = memory[p_name]
            
            # Fallback if termination step was missed natively (rare but possible in custom envs)
            while len(p_mem["actions"]) > len(p_mem["rewards"]):
                p_mem["rewards"].append(0.0)
                
            if len(p_mem["actions"]) == 0:
                continue
                
            returns = discount_rewards(p_mem["rewards"])
            returns_t = torch.tensor(returns).to(device)
            
            log_probs = torch.cat(p_mem["log_probs"])
            values = torch.cat(p_mem["values"]).squeeze(-1)
            
            advantage = returns_t - values.detach()
            
            # Normalize advantages for stability
            advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-8)
            
            actor_loss = -(log_probs * advantage).mean()
            critic_loss = torch.nn.functional.mse_loss(values, returns_t)
            
            # Entropy bonus to encourage exploration
            # Since we didn't store exactly entropy sum, we skip it or approximate
            total_loss = actor_loss + 0.5 * critic_loss
            total_loss.backward()
            
            episode_loss += total_loss.item()
            
        optimizer.step()
        
        if (episode + 1) % 5 == 0:
            print(f"Episode {episode + 1} completed. AC Loss: {episode_loss:.4f} | Turns: P1({len(memory['player_1']['actions'])}), P2({len(memory['player_2']['actions'])})")

    # Run one sample evaluation episode at the end
    evaluate_agent(agent, device)

if __name__ == "__main__":
    run_self_play(num_episodes=100)
