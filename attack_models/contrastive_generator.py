import torch as th
import torch.nn as nn
import torch.nn.functional as F
import dgl
import dgl.function as fn
from utils.attack_util import apply_non_linearity, top_k, top_similarity

"""
自定义GCN卷积层
"""
class GCNConv_dense(nn.Module):
    def __init__(self, input_size, output_size):
        super(GCNConv_dense, self).__init__()
        self.linear = nn.Linear(input_size, output_size)

    def init_para(self):
        self.linear.reset_parameters()

    def forward(self, input, A):
        hidden = self.linear(input)
        output = th.matmul(A, hidden)
        return output

"""
图编码器
"""
class GraphEncoder(nn.Module):
    def __init__(self, nlayers, in_dim, hidden_dim, emb_dim, proj_dim, dropout, dropout_adj):

        super(GraphEncoder, self).__init__()
        """
        图卷积dropout以及输入邻接矩阵dropout
        """
        self.dropout = dropout
        self.dropout_adj_p = dropout_adj
        self.dropout_adj = nn.Dropout(p=dropout_adj)

        """
        GCN编码层
        """
        self.gnn_encoder_layers = nn.ModuleList()
        self.gnn_encoder_layers.append(GCNConv_dense(in_dim, hidden_dim))
        for _ in range(nlayers - 2):
            self.gnn_encoder_layers.append(GCNConv_dense(hidden_dim, hidden_dim))
        self.gnn_encoder_layers.append(GCNConv_dense(hidden_dim, emb_dim))
        
        """
        线性投影层
        """
        self.proj_head = nn.Sequential(nn.Linear(emb_dim, proj_dim), nn.ReLU(inplace=True),
                                           nn.Linear(proj_dim, proj_dim))
    
    def forward(self,x, Adj_):
        Adj = self.dropout_adj(Adj_)
        for conv in self.gnn_encoder_layers[:-1]:
            x = conv(x, Adj)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.gnn_encoder_layers[-1](x, Adj)
        z = self.proj_head(x)
        return z, x
    
class StructureGenerator(nn.Module):
    """
    图结构学习器
    """
    def __init__(self, nlayers, feature_size, k, knn_metric, threshold, i, mlp_act):
        """
        nlayers: 模型层数
        isize: 输入维度
        k: top-k值
        knn_metric: KNN衡量标准
        thresholds: 相似度阈值
        i: elu激活函数参数
        mlp_act: 激活函数
        """
        super(StructureGenerator, self).__init__()
        self.layers = nn.ModuleList()
        if nlayers == 1:
            self.layers.append(nn.Linear(feature_size, feature_size,))
        else:
            self.layers.append(nn.Linear(feature_size, feature_size))
            for _ in range(nlayers - 2):
                self.layers.append(nn.Linear(feature_size, feature_size))
            self.layers.append(nn.Linear(feature_size, feature_size))

        self.input_dim = feature_size
        self.output_dim = feature_size
        self.k = k
        self.knn_metric = knn_metric
        self.threshold = threshold
        self.non_linearity = 'relu'
        self.param_init()
        self.i = i
        self.mlp_act = mlp_act

    def internal_forward(self, h):
        """
        利用已有邻接矩阵计算图节点嵌入表示
        """
        for i, layer in enumerate(self.layers):
            h = layer(h)
            if i != (len(self.layers) - 1):
                if self.mlp_act == "relu":
                    h = F.relu(h)
                elif self.mlp_act == "tanh":
                    h = F.tanh(h)
        return h

    def param_init(self):
        """
        初始化模型参数
        """
        for layer in self.layers:
            layer.weight = nn.Parameter(th.eye(self.input_dim))

    def forward(self, features):
        """
        计算节点相似度，获得邻接矩阵
        """
        embeddings = self.internal_forward(features)
        embeddings = F.normalize(embeddings, dim=1, p=2)
        similarities = th.mm(embeddings, embeddings.t())
        similarities = top_k(similarities, self.k + 1)
        # similarities = top_similarity(similarities, self.threshold)
        similarities = apply_non_linearity(similarities, self.non_linearity, self.i)
        return similarities