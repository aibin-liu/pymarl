import torch as th

import torch.nn as nn
import torch.nn.functional as F


class CostMixer(nn.Module):
    """
    Mixes agent cost-utilities into a global cost prediction using a QMIX-style architecture.
    Takes individual agent costs and outputs a global cost estimate Q_C.
    """
    
    def __init__(self, args):
        super(CostMixer, self).__init__()
        self.args = args
        
        self.state_dim = int(th.prod(th.tensor(args.state_shape)))
        
        # Hypernetwork that generates weights for mixing
        self.hyper_w_1 = nn.Sequential(
            nn.Linear(self.state_dim, args.hypernet_layers),
            nn.ReLU(),
            nn.Linear(args.hypernet_layers, args.n_agents * args.hypernet_embed)
        )
        self.hyper_w_final = nn.Sequential(
            nn.Linear(self.state_dim, args.hypernet_layers),
            nn.ReLU(),
            nn.Linear(args.hypernet_layers, args.hypernet_embed)
        )
        
        # Bias networks
        self.hyper_b_1 = nn.Linear(self.state_dim, args.hypernet_embed)
        self.hyper_b_final = nn.Sequential(
            nn.Linear(self.state_dim, args.hypernet_layers),
            nn.ReLU(),
            nn.Linear(args.hypernet_layers, 1)
        )
    
    def forward(self, agent_costs, states):
        """
        Args:
            agent_costs: (batch_size, n_agents) - agent cost-utilities
            states: (batch_size, state_dim) - global state
        
        Returns:
            q_c: (batch_size, 1) - global cost prediction
        """
        batch_size = agent_costs.size(0)
        
        states = states.reshape(batch_size, self.state_dim)
        
        # First mixing layer weights and biases
        w_1 = th.abs(self.hyper_w_1(states)).view(batch_size, self.args.n_agents, -1)
        b_1 = self.hyper_b_1(states).view(batch_size, -1, 1)
        
        # First mixing layer
        agent_costs_expanded = agent_costs.view(batch_size, self.args.n_agents, 1)
        hidden = F.elu(th.baddbmm(b_1, w_1.transpose(1, 2), agent_costs_expanded))
        
        # Final layer weights and biases
        w_final = th.abs(self.hyper_w_final(states)).view(batch_size, -1, 1)
        b_final = self.hyper_b_final(states).view(batch_size, 1, 1)
        
        # Final mixing layer
        q_c = th.baddbmm(b_final, w_final.transpose(1, 2), hidden)
        
        return q_c.view(batch_size, 1)