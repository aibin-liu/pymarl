import torch as th
import torch.nn as nn
import torch.nn.functional as F

class UrgencyAttentionHead(nn.Module):
    def __init__(self, input_shape, args):
        super(UrgencyAttentionHead, self).__init__()
        self.args = args
        # Shallow MLP structure as specified in your research report
        self.fc1 = nn.Linear(input_shape, args.uah_hidden_dim)
        self.fc2 = nn.Linear(args.uah_hidden_dim, 1)

    def forward(self, state):
        # Input 's' is the global system state
        x = F.relu(self.fc1(state))
        # Sigmoid constrains output w_s to [0, 1]
        w_s = th.sigmoid(self.fc2(x))
        return w_s