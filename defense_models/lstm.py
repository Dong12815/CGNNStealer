import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import roc_auc_score, roc_curve, accuracy_score, precision_score, recall_score, f1_score
from torch.nn.utils.rnn import pad_sequence

class StandardLSTM(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers=1, batch_first=True, dropout = 0.3, n_classes = 2, classification = False):
        super(StandardLSTM, self).__init__()
        self.hidden_size = hidden_size
        self.n_classes = 2
        self.classification = classification
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=batch_first
        )
        if self.classification:
            self.fc = nn.Linear(hidden_size, n_classes)
            self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        outputs, (h_n, c_n) = self.lstm(x) 
        if self.classification:
            h_n = self.dropout(h_n[-1])  # 取最后一层的输出 [batch_size, hidden_dim]
            outputs = self.fc(h_n)  # [batch_size, num_classes]
        return outputs, (h_n, c_n)

    def process_sequence(self, x):
        outputs, _ = self.forward(x)
        return outputs