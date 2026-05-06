import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import ipdb
import networkx as nx
import dgl
from sklearn.neighbors import kneighbors_graph
# from utils import top_k, apply_non_linearity, top_similarity

class FeatureGenerator(nn.Module):
    def __init__(self, nz = 100, dropout = 0.5, feature_size = 1600):
        """
        特征生成器：
        nz：生成器输入特征维度
        dropout：dropout值
        feature_size：生成的特征维度
        """
        super(FeatureGenerator, self).__init__() 
        self.feature_size = feature_size
        self.hidden_size = self.feature_size
        self.dropout = dropout
        
        """
        三层模型，层之间做BatchNorm
        """
        self.l1 = nn.Sequential(nn.Linear(nz, self.hidden_size), nn.ReLU())
        self.l2 = nn.Sequential(torch.nn.BatchNorm1d(self.hidden_size))
        self.l3 = nn.Sequential(nn.Linear(self.hidden_size, self.hidden_size), nn.ReLU())
        self.l4 = nn.Sequential(torch.nn.BatchNorm1d(self.hidden_size))
        self.l5 = nn.Sequential(nn.Linear(self.hidden_size, self.feature_size), nn.Tanh())
    
    def init_param(self):
        """
        初始化模型参数
        """
        self.l1[0].weight = nn.init.xavier_uniform_(self.l1[0].weight)
        self.l2[0].weight = nn.init.normal_(self.l2[0].weight, mean=1.0, std=0.02)
        self.l3[0].weight = nn.init.xavier_uniform_(self.l3[0].weight)
        self.l4[0].weight = nn.init.normal_(self.l4[0].weight, mean=1.0, std=0.02)
        self.l5[0].weight = nn.init.xavier_uniform_(self.l5[0].weight)

    def forward(self, z, pre_x=False):
        """
        前向传播，生成节点特征
        """
        h1 = self.l1(z.view(z.shape[0],-1))
        h1 = F.dropout(h1, p=self.dropout)
        h2 = self.l2(h1)
        h3 = self.l3(h2)
        h3 = F.dropout(h3, p=self.dropout)
        h4 = self.l4(h3)
        h5 = self.l5(h4)
        h5 = F.dropout(h5, p=self.dropout)
        return h5