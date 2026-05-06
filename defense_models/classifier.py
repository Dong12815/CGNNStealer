import torch as th
import torch.nn as nn
import torch.nn.functional as F

class BinaryClassifier(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers, dropout_rate=0.2):
        super(BinaryClassifier, self).__init__()
        
        # 构建隐藏层
        layers = []
        prev_dim = input_dim
        
        for _ in range(num_layers):
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout_rate))
            prev_dim = hidden_dim
        
        # 输出层
        layers.append(nn.Linear(prev_dim, 1))
        layers.append(nn.Sigmoid())
        
        self.model = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.model(x)

class mlp_nn(nn.Module):
    def __init__(self, input_dim, hidden_layers, dropout=0.0):
        super().__init__()
        layers = list()
        hidden_layer_num = len(hidden_layers)

        for i in range(hidden_layer_num):
            if i == 0:
                layers.append(nn.Linear(input_dim, hidden_layers[i]))
            else:
                layers.append(nn.Linear(hidden_layers[i-1], hidden_layers[i]))
            
            layers.append(nn.ReLU())
            
            if (i+1) % 2 == 0 and i != (hidden_layer_num - 1) and dropout != 0.0:
                layers.append(nn.Dropout(dropout))
        
        layers.append(nn.Linear(hidden_layers[-1], 2))
        self.predict_layers = nn.Sequential(*layers)


    def forward(self, input):
        output = self.predict_layers(input)
        return output