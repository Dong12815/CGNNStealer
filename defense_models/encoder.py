from dgl.nn import GraphConv
import torch.nn.functional as F
import torch.nn as nn

"""
Graph Encoder for Seat
"""
class SeatEncoder(nn.Module):
    def __init__(self,
                in_feats,
                 n_hidden,
                 n_layers,
                 dropout
                ):
        super().__init__()
        self.in_feats = in_feats
        self.n_layers = n_layers
        self.n_hidden = n_hidden
        self.dropout = dropout
        self.data_save_path = None
        self.layers = nn.ModuleList()

        self.layers.append(GraphConv(self.in_feats, self.n_hidden))
        for i in range(1, n_layers):
            self.layers.append(GraphConv(self.n_hidden, self.n_hidden))

    def forward(self, g, features):
        h = features
        for i in range(0, self.n_layers):
            h = self.layers[i](g, h)
            h = F.relu(h)
            h = F.dropout(h, self.dropout, training=self.training)
        return h
    
    def __len__(self):
        return self.n_layers