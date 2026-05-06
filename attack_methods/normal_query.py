import torch
import torch.nn as nn
import torch.optim as optim
import logging
import dgl
import random
"""
使用目标模型训练图查询目标模型(仅用于测试检测方法)
"""
class NormalQuery:
    def __init__(self, g, target_model, device):
        self.device = device
        self.g = g
        self.target_model = target_model

    def attack(self, num_queries):
        """
        执行攻击，攻击轮次等于num_queries
        """
        for epoch in range(1, num_queries+1):
            num_nodes_to_sample = 128

            # 2. 随机选择节点索引
            selected_indices = torch.randperm(self.g.num_nodes())[:num_nodes_to_sample].to(self.device)

            # 3. 创建子图
            qeury_g = self.g.subgraph(selected_indices)
            query_g = qeury_g.to(self.device)
            """
            查询目标模型
            """
            with torch.no_grad():
                query_preds, _ = self.target_model(query_g, query_g.ndata['features'])
            
            logging.info("Query: {} | Node Count {}".format(epoch, num_nodes_to_sample))