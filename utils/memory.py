
import numpy as np
import dgl
import torch
import random
from torch.utils.data import Dataset

class GraphMemory(Dataset):
    """
    子图筛选缓存单元
    """
    def __init__(self, n_classes, unique_labels, budget, device):
        """
        device: gpu编号
        n_classes: 分类类别数量
        unique_labels: 目标模型分类类别
        budget: 缓存模块总大小
        min_length: 每个类别最少缓存的子图数量
        sub_graphs: 每个类别缓存的子图列表
        lengths: 每个类别当前缓存的子图数量
        budgets: 每个类别可缓存的最大子图数量
        embs: 子图中心节点对应嵌入表示
        """
        self.device = device
        self.n_classes = n_classes
        self.unique_labels = unique_labels
        self.budget = budget

        self.min_length = self.budget // self.n_classes + self.budget % self.n_classes
        self.sub_graphs = dict(zip(np.array(self.unique_labels), [[] for _ in range(self.n_classes)]))
        self.lengths = dict(zip(np.array(self.unique_labels), [0 for _ in range(self.n_classes)]))
        self.budgets = dict(zip(np.array(self.unique_labels), [self.budget for _ in range(self.n_classes)]))
        self.embs = dict(zip(np.array(self.unique_labels), [[] for _ in range(self.n_classes)]))
    
    def init_memory(self, neighbors, graph, labels, embeddings):
        """
        初始化缓存单元
        """
        nodes = graph.nodes()
        for node in nodes:
            """
            划分输入图的每个节点对应k阶级子图，存储到对应子图列表
            """
            sub_graph, node_ids_in_subgraph = dgl.khop_in_subgraph(graph, node, k=neighbors)
            train_mask = torch.zeros(sub_graph.num_nodes(), dtype=torch.bool).to(self.device)
            train_mask[node_ids_in_subgraph] = True
            sub_graph.ndata['train_mask'] = train_mask
            sub_labels = torch.tensor(labels[node]).expand(sub_graph.num_nodes()).to(self.device)
            sub_graph.ndata['labels'] = sub_labels
            self.sub_graphs[labels[node].item()].append(sub_graph)
            self.embs[labels[node].item()].append(embeddings[node])
            self.lengths[labels[node].item()] += 1
        """
        如果子图队列长度超过对应budget，则FIFO截断
        """
        for label in np.array(self.unique_labels):
            if self.lengths[label] > self.budgets[label]:
                self.sub_graphs[label] = self.sub_graphs[label][self.lengths[label] - self.budgets[label]:]
                self.embs[label] = self.embs[label][self.lengths[label] - self.budgets[label]:]
                self.lengths[label] = self.budgets[label] 

    def update(self, graph, neighbors, selected, embeddings):
        """
        更新缓存单元
        """
        for label, nodes in selected.items():
            """
            将selected中的对应类别子图存储到对应子图序列
            """
            for node in nodes:
                sub_graph, node_ids_in_subgraph = dgl.khop_in_subgraph(graph, node, k=neighbors)
                train_mask = torch.zeros(sub_graph.num_nodes(), dtype=torch.bool).to(self.device)
                train_mask[node_ids_in_subgraph] = True
                sub_graph.ndata['train_mask'] = train_mask
                sub_labels = torch.tensor([label], dtype = torch.int64).expand(sub_graph.num_nodes()).to(self.device)
                sub_graph.ndata['labels'] = sub_labels
                self.sub_graphs[label].append(sub_graph)
                self.embs[label].append(embeddings[node])
            self.lengths[label] += len(nodes)
        """
        如果子图队列长度超过对应budget，则FIFO截断
        """
        for label in np.array(self.unique_labels):
            if self.lengths[label] > self.budgets[label]:
                self.sub_graphs[label] = self.sub_graphs[label][self.lengths[label] - self.budgets[label]:]
                self.embs[label] = self.embs[label][self.lengths[label] - self.budgets[label]:]
                self.lengths[label] = self.budgets[label]

    def label_length(self, label):
        """
        返回标签对应的子图缓存队列长度
        """
        return self.lengths[label.item()]

    def label_center(self, label):
        """
        获取子图队列的embedding中心
        """
        if len(self.embs[label]) > 0:
            return torch.mean(torch.stack(self.embs[label]).to(self.device), dim = 0)
        else:
            return None


    def train_set(self, batch_size):
        """
        获取回放训练图
        """
        train_set = []
        """
        avg_count:每个子图队列需要采样的子图数量
        sampling_count:每个子图队列可以采样的子图数量
        remain_count:avg_count-sampling_count（剩余需要采样的子图数量）
        """
        avg_count = dict(zip(np.array(self.unique_labels), [batch_size // self.n_classes for _ in range(self.n_classes)]))
        sampling_count = dict(zip(np.array(self.unique_labels), [0 for _ in range(self.n_classes)]))
        remain_count = dict(zip(np.array(self.unique_labels), [0 for _ in range(self.n_classes)]))
        left = 0
        if batch_size % self.n_classes > 0:
            left = batch_size % self.n_classes
            for _ in range(left):
                random_label = random.choice(self.unique_labels)
                avg_count[random_label.item()] += 1
        
        """
        如果avg_count < length，则全部采样，计算剩余数量
        """
        remain = 0
        for label in np.array(self.unique_labels):
            if self.lengths[label] > avg_count[label]:
                sampling_count[label] = avg_count[label]
                remain_count[label] = self.lengths[label] - avg_count[label]
            else:
                remain += (avg_count[label] - self.lengths[label])
                sampling_count[label] = self.lengths[label]
                remain_count[label] = 0
        
        """
        针对剩余采样数量，从还有子图的队列中进行采样
        """
        if remain:
            for i in range(remain):
                filtered_labels = [k for k, v in remain_count.items() if v != 0]
                label = random.choice(filtered_labels)
                sampling_count[label.item()] += 1
                remain_count[label.item()] -= 1
        
        """
        将所有子图组合成一个训练图
        """
        for label in np.array(self.unique_labels):
            train_set += random.sample(self.sub_graphs[label], k = sampling_count[label])
        train_graph = dgl.batch(train_set)
        return train_graph.to(self.device)
    
    def get_length_by_label(self, label):
        """
        返回标签对应的子图缓存队列长度
        """
        return self.lengths[label.item()]

    def __len__(self):
        return self.total_budget

    def __getitem__(self, idx):
        for key, value in self.lengths:
            if idx < value:
                return self.sub_graphs[key][idx] 
            else:
                idx -= value
        return None