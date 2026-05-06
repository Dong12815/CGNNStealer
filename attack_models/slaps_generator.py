import dgl.function as fn
import torch
import torch.nn as nn
import dgl
import numpy as np
import scipy.sparse as sp
import torch.nn.functional as F
from sklearn.neighbors import kneighbors_graph
from utils.attack_util import top_k, apply_non_linearity, normalize

"""
自定义GCN卷积层（稀疏）
"""
class GCNConv_dgl(nn.Module):
    def __init__(self, input_size, output_size):
        super(GCNConv_dgl, self).__init__()
        self.linear = nn.Linear(input_size, output_size)

    def forward(self, x, g):
        with g.local_scope():
            g.ndata['h'] = self.linear(x)
            g.update_all(fn.u_mul_e('h', 'w', 'm'), fn.sum(msg='m', out='h'))
            return g.ndata['h']

"""
自定义GCN卷积层（稠密）
"""
class GCNConv_dense(nn.Module):
    def __init__(self, input_size, output_size):
        super(GCNConv_dense, self).__init__()
        self.linear = nn.Linear(input_size, output_size)

    def init_para(self):
        self.linear.reset_parameters()

    def forward(self, input, A):
        hidden = self.linear(input)
        output = torch.matmul(A, hidden)
        return output

class StructureLearner(nn.Module):
    def __init__(self, nlayers, sl_isize, sl_hsize, sl_osize, cl_isize, cl_hsize, cl_osize, k, knn_metric, non_linearity, i, sparse, mlp_act, dropout, dropout_adj):
        """
        nlayers:GNN层和内部线性层的层数
        sl_isize:内部线性层输入维度
        sl_hsize:内部线性层隐藏维度
        sl_osize:内部线性层输出维度
        cl_isize:GNN层输入维度
        cl_hsize:GNN层隐藏维度
        cl_osize:GNN层输出维度
        k:KNN图结构生成k值大小
        knn_metric:KNN度量方式（默认为cosine）
        non_linearity：ADJ非线性激活函数类型
        i:elu激活函数参数
        sparse:ADJ是否采用稀疏存储
        mlp_act:内部线性层激活函数
        """
        
        super(StructureLearner, self).__init__()

        """
        定义GNN层
        """
        self.classification_layers = nn.ModuleList()
        self.classification_layers.append(GCNConv_dense(cl_isize, cl_hsize))
        for _ in range(nlayers - 2):
            self.classification_layers.append(GCNConv_dense(cl_hsize, cl_hsize))
        self.classification_layers.append(GCNConv_dense(cl_hsize, cl_osize))

        """
        定义内部线性层
        """
        self.layers = nn.ModuleList()
        if nlayers == 1:
            self.layers.append(nn.Linear(sl_isize, sl_hsize))
        else:
            self.layers.append(nn.Linear(sl_isize, sl_hsize))
            for _ in range(nlayers - 2):
                self.layers.append(nn.Linear(sl_hsize, sl_hsize))
            self.layers.append(nn.Linear(sl_hsize, sl_osize))

        """
        定义Dropout层
        """
        self.dropout = dropout
        self.dropout_adj = nn.Dropout(p=dropout_adj)
        self.dropout_adj_p = dropout_adj
        
        self.input_dim = sl_isize
        self.output_dim = sl_osize
        self.k = k
        self.knn_metric = knn_metric
        self.non_linearity = non_linearity
        self.i = i
        self.sparse = sparse
        self.mlp_act = mlp_act

        """
        初始化内部线性层
        """
        self.mlp_knn_init()

    def mlp_knn_init(self):
        """
        初始化内部线性层,层权重为单位矩阵
        """
        for layer in self.layers:
            layer.weight = nn.Parameter(torch.eye(self.input_dim))


    def internal_forward(self, h):
        for i, layer in enumerate(self.layers):
            h = layer(h)
            if i != (len(self.layers) - 1):
                if self.mlp_act == "relu":
                    h = F.relu(h)
                elif self.mlp_act == "tanh":
                    h = F.tanh(h)
        return h

    def get_adj(self, h):
        """
        使用内部线性层获得节点嵌入，计算节点相似度，进行非线性转换获得邻接矩阵
        """
        embeddings = self.internal_forward(h)
        embeddings = F.normalize(embeddings, dim=1, p=2)
        similarities = torch.mm(embeddings, embeddings.t())
        similarities = top_k(similarities, self.k + 1)
        Adj_ = apply_non_linearity(similarities, self.non_linearity, self.i)
        if not self.sparse:
            Adj_ = (Adj_ + Adj_.T) / 2
            Adj_ = normalize(Adj_, 'sym')
        return Adj_

    def forward(self, features, x):
        """
        根据节点特征获得邻接矩阵
        """
        Adj_ = self.get_adj(features)

        """
        根据矩阵稀疏与否执行dropout
        """
        if self.sparse:
            Adj = Adj_
            Adj.edata['w'] = F.dropout(Adj.edata['w'], p=self.dropout_adj_p, training=self.training)
        else:
            Adj = self.dropout_adj(Adj_)
        
        """
        利用GNN层计算去噪结果
        """
        for i, conv in enumerate(self.classification_layers[:-1]):
            x = conv(x, Adj)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.classification_layers[-1](x, Adj)
        return x, Adj_