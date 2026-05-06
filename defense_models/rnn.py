import torch.nn as nn
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pad_sequence
import torch.optim as optim

class StandardRNN(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers=1, batch_first=True, classification = False):
        super(StandardRNN, self).__init__()
        self.hidden_size = hidden_size
        self.rnn = nn.RNN(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=batch_first
        )
        self.classification = classification
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size, hidden_size//2),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_size//2, 2)
        )

    def forward(self, x):
        outputs, h_n = self.rnn(x)
        if self.classification:
            outputs = self.classifier(h_n[-1])  
        return outputs, h_n

    def process_sequence(self, x, use_mapping = False):
        outputs, h_t = self.forward(x)
        return outputs