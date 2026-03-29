import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

class ActorCritic(nn.Module):
    def __init__(self, board_channels=4, board_size=6, action_dim=1296):
        super(ActorCritic, self).__init__()
        self.input_dim = board_channels * board_size * board_size
        
        # Shared features
        self.fc1 = nn.Linear(self.input_dim, 256)
        self.fc2 = nn.Linear(256, 256)
        
        # Actor head
        self.actor = nn.Linear(256, action_dim)
        
        # Critic head
        self.critic = nn.Linear(256, 1)
        
    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        
        logits = self.actor(x)
        value = self.critic(x)
        return logits, value

    def get_action_and_value(self, obs, action_mask, action=None):
        """
        Expects batched inputs.
        obs: (batch_size, 144)
        action_mask: (batch_size, 1296) boolean or 0/1 indicator
        """
        logits, value = self(obs)
        
        masked_logits = logits.masked_fill(action_mask == 0.0, -float('inf'))
        
        # Categorical handles softmax internally using logits
        pi = Categorical(logits=masked_logits)
        
        if action is None:
            action = pi.sample()
            
        return action, pi.log_prob(action), pi.entropy(), value
