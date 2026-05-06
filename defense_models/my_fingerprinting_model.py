import torch
import dgl
import torch.nn.functional as F

class Value_Predictor(torch.nn.Module):
    """
    Critic模型
    """
    def __init__(self, in_feats, h_feats, dropout_gnn = 0.2, dropout_linear = 0.2):
        super(Value_Predictor, self).__init__()
        
        self.gc1 = dgl.nn.GraphConv(in_feats, h_feats, norm='both')
        self.gc2 = dgl.nn.GraphConv(h_feats, h_feats, norm='both')
        self.projector1 = torch.nn.Linear(h_feats, h_feats*2)
        self.projector2 = torch.nn.Linear(h_feats*2, h_feats)
        self.regressor = torch.nn.Linear(h_feats, 1)
        
        self.activation = torch.nn.ReLU()
        self.dropout_gnn = torch.nn.Dropout(dropout_gnn)
        self.dropout_linear = torch.nn.Dropout(dropout_linear)

    def forward(self, graph, node_index, k_neighbors = 2):
        g, node_index = dgl.khop_in_subgraph(graph, node_index, k_neighbors) 
        h1 = self.dropout_gnn(self.activation(self.gc1(g, g.ndata['features'])))
        h2 = self.dropout_gnn(self.activation(self.gc2(g, h1)))
        h3 = self.dropout_linear(self.activation(self.projector1(h2)))
        h4 = self.dropout_linear(self.activation(self.projector2(h3)))
        value = self.regressor(h4[node_index])

        return value.squeeze(-1)

class Node_Generator(torch.nn.Module):
    """
    节点生成模型
    """
    def __init__(self, in_feats, h_feats, encode_option = 2):
        super(Node_Generator, self).__init__()
        self.conv1 = dgl.nn.GraphConv(in_feats, h_feats, norm='both')
        self.conv2 = dgl.nn.GraphConv(h_feats, h_feats, norm='both')
        self.encode_option = encode_option

        if encode_option == 0:
            self.generator = torch.nn.Linear(h_feats, 2*in_feats)
        elif encode_option == 1:
            self.generator = torch.nn.Linear(2 * h_feats, 2*in_feats)
        else:
            self.generator = torch.nn.Linear(3 * h_feats, 2*in_feats)

        self.activation = torch.nn.LeakyReLU()
        self.in_feats = in_feats

    def forward(self, g, node_index, temperature=0.1):
        h = self.activation(self.conv1(g, g.ndata['features']))
        h = self.activation(self.conv2(g, h))
        """
        使用卷积层对输入编码
        """
        if self.encode_option == 0:
            h = h[node_index]
        elif self.encode_option == 1:
            h = torch.cat((h.mean(0), h.max(0).values))
        else:
            h = torch.cat((h.mean(0), h.max(0).values, h[node_index]))

        """
        线性层处理编码
        """
        feature_dist = self.generator(h)
        """
        根据线性层处理结果，获得均值和标准差
        """
        mu = feature_dist[:self.in_feats]
        sigma = torch.abs(feature_dist[self.in_feats:])

        """
        正态分布采样节点特征
        """
        dist = torch.distributions.Normal(mu, sigma)
        feat = dist.sample()
        """
        返回结果和对应概率
        """
        log_prob = dist.log_prob(feat).mean()
        return feat, [mu, sigma], log_prob

class Edge_Sampler(torch.nn.Module):
    """
    边采样器
    """
    def __init__(self, in_feats, h_feats, alpha_n=1000000):
        super(Edge_Sampler, self).__init__()
        """
        图卷积层
        """
        self.conv1 = dgl.nn.GraphConv(in_feats, h_feats, norm='both')
        self.conv2 = dgl.nn.GraphConv(h_feats, h_feats, norm='both')
        """
        回归层
        """
        self.regressor = torch.nn.Linear(in_feats + h_feats * 2, 1)
        self.activation = torch.nn.LeakyReLU()
        self.alpha_n = alpha_n

    def forward(self, g, node_index, edge_set):
        """
        计算目前未连接新节点的节点数量
        """
        num_candidate_dst = g.number_of_nodes() - 1 - len(edge_set)
        mask = [i for i in range(g.number_of_nodes() - 1) if i not in edge_set]

        """
        为目标节点的邻居添加偏置（尽可能从目标节点的邻居节点中选择）
        """
        # alpha_n=1000000
        node_neighbors = g.predecessors(node_index)[:-1]
        node_neighbors_mask = torch.zeros(g.number_of_nodes() - 1)
        node_neighbors_mask[node_neighbors] = self.alpha_n
        node_neighbors_mask = node_neighbors_mask[mask].to(g.device)
        
        """
        将插入新节点的特征复制num_candidate_dst份，维度(num_candidate_dst, hidden_size)
        """
        sampled_feature = g.ndata['features'][-1].expand((num_candidate_dst, -1))

        h = self.activation(self.conv1(g, g.ndata['features']))
        h = self.activation(self.conv2(g, h))
        """
        将node_index的编码复制num_candidate_dst份，维度(num_candidate_dst, hidden_size)
        """
        target_node_embedding = h[node_index].expand((num_candidate_dst, -1))        
        candidate_dst_h = h[mask]
        
        """
        创建编码输入
        """
        h = torch.cat((candidate_dst_h, sampled_feature, target_node_embedding), dim = 1)
        
        """
        计算采样概率
        """
        feature_dist = self.regressor(h).squeeze() + node_neighbors_mask
        feature_dist = F.softmax(feature_dist, dim=0)

        """
        获得采样结果和概率
        """
        dist = torch.distributions.OneHotCategorical(probs=feature_dist)
        sample = dist.sample()
        log_prob = dist.log_prob(sample)

        sample_ = torch.zeros(g.number_of_nodes() - 1).to(g.device)
        sample_[mask] = sample
        return sample_, log_prob
    