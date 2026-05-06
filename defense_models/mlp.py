import torch.nn as nn
import torch.nn.functional as F
import torch as th

class StateTransformMLP(nn.Module):
    def __init__(self, input_dim, hidden_dim , output_dim):
        super(StateTransformMLP, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, prob_factor):
        x = prob_factor
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x

class SimpleMLP(nn.Module):
    def __init__(self, input_size, hidden_size1, hidden_size2):
        super(SimpleMLP, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size1)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Linear(hidden_size1, hidden_size2)
        self.relu2 = nn.ReLU()

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu1(x)
        x = self.fc2(x)
        x = self.relu2(x)
        return x

    def process_sequence(self, inputs):
        batch_size, seq_len, input_size = inputs.size()
        outputs = []

        for t in range(seq_len):
            h_it = inputs[:, t, :]  
            hidden_state = self.forward(h_it)
            outputs.append(hidden_state.unsqueeze(1))

        return th.cat(outputs, dim=1)