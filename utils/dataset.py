import networkx as nx
from graphgallery.datasets import NPZDataset
import dgl
from dgl.data.utils import split_dataset
import os
import numpy as np
import pickle
import torch as th
from ogb.nodeproppred import DglNodePropPredDataset
from sklearn.model_selection import train_test_split

"""
导入ogbn-arxiv数据集
"""
class ObgnArxiv:
    def __init__(self, transductive, data_path = 'datasets'):
        print('Loading Arxiv dataset...')
        self.data_path = data_path
        dataset = DglNodePropPredDataset('ogbn-arxiv', transductive)
        raw_g, self.labels = dataset[0]
        src, dst = raw_g.all_edges()
        self.g = dgl.graph((src, dst))
        self.g.add_edges(*(dst, src))
        self.g = self.g.remove_self_loop().add_self_loop()
        self.g.ndata['features'] = raw_g.ndata['feat']
        self.g.ndata['year'] = th.squeeze(raw_g.ndata['year'], dim = 1)
        self.g.ndata['labels'] = th.squeeze(self.labels, dim = 1)
        self.idx = dataset.get_idx_split()
        self.feature_size = self.g.ndata['features'].shape[1]
        self.n_classes = len(th.unique(self.g.ndata['labels']))
        # print(self.idx)

    def get_train(self):
        train_g = self.g.subgraph(self.idx['train'])
        return train_g

    def get_test(self):
        test_g = self.g.subgraph(self.idx['test'])
        return test_g

    def get_val(self):
        val_g = self.g.subgraph(self.idx['valid'])
        return val_g

    def get_query(self, ratio = 1):
        query_idx = self.get_query_idx()
        query_g = self.g.subgraph(query_idx[:int(query_idx.shape[0] * ratio)])
        return query_g

    def get_train_idx(self):
        return self.idx['train']

    def get_test_idx(self):
        return self.idx['test']

    def get_valid_idx(self):
        return self.idx['valid']
    
    def get_query_idx(self):
        return th.cat((self.idx['train'], self.idx['valid']))
    
    def get_labels(self):
        unique_labels, counts = th.unique(self.g.ndata['labels'], return_counts=True)
        return unique_labels
    
"""
导入Cora,Citeseer以及Pubmed数据集
"""
class GraphGallery:
    def __init__(self, dataset_name, save_path, device, transductive, frac_list = [0.5,0.2,0.3], shadow_model = False):
        data = NPZDataset(dataset_name, verbose=False)
        graph = data.graph
        # print(graph)
        nx_g = nx.from_scipy_sparse_array(graph.adj_matrix)
        for node_id, node_data in nx_g.nodes(data=True):
            node_data["features"] = graph.node_attr[node_id].astype(np.float32)
            if dataset_name in ['blogcatalog', 'flickr']:
                node_data["labels"] = graph.label[node_id].astype(np.compat.long) - 1
            else:
                node_data["labels"] = graph.label[node_id].astype(np.compat.long)
        
        dgl_graph = dgl.from_networkx(nx_g, node_attrs=['features', 'labels'])

        self.g = dgl.add_self_loop(dgl_graph)
        self.file_name = save_path + '/splits_%s_%s_%s'%(frac_list[0], frac_list[1], frac_list[2])
        self.shadow_file_name = '/shadow_splits_%s_%s_%s'%(frac_list[0], frac_list[1], frac_list[2])
        # args.encode_option = (args.encode_option + 1) % 3
        self.frac_list = frac_list
        self.device = device
        self.transductive = transductive
        self.feature_size = self.g.ndata['features'].shape[1]
        self.n_classes = len(th.unique(self.g.ndata['labels']))
        self.shadow_model = shadow_model

        os.makedirs(save_path, exist_ok=True)
        if self.shadow_model:
            if os.path.exists(self.shadow_file_name):
                self.splits = pickle.load(open(self.shadow_file_name, 'rb'))
            else:
                self.splits = self.shadow_data_split(save_path)
        else:
            if os.path.exists(self.file_name):
                self.splits = pickle.load(open(self.file_name, 'rb'))
            else:
                self.splits = self.data_split(save_path)
        

    def data_split(self, save_path):
        train_subset, val_subset, test_subset = dgl.data.utils.split_dataset(
            self.g, frac_list=self.frac_list, shuffle=True)
        splits = {"train":train_subset, "test":test_subset, "val":val_subset}
        os.makedirs(save_path, exist_ok=True)
        pickle.dump(splits, open(save_path + '/splits_%s_%s_%s'%(self.frac_list[0], self.frac_list[1], self.frac_list[2]), 'wb'))
        return splits

    def shadow_data_split(self, save_path):
        assert len(self.frac_list) == 3, "frac_list 必须包含3个元素"
        assert sum(self.frac_list) == 1, "frac_list 的总和必须为1"
        
        # 先分出测试集
        train_val_idx, test_idx = train_test_split(
            self.g.nodes(), 
            test_size=self.frac_list[2],
            stratify=self.g.ndata['labels'],
            random_state=42
        )
        
        # 再从剩余中分出训练集和验证集
        val_ratio_adjusted = self.frac_list[1] / (self.frac_list[0] + self.frac_list[1])
        train_idx, val_idx = train_test_split(
            train_val_idx,
            test_size=val_ratio_adjusted,
            stratify=self.g.ndata['labels'][train_val_idx],
            random_state=42
        )
        from dgl.data.utils import Subset

        splits = {
            "train": dgl.data.utils.Subset(self.g, np.array(train_idx)),  # 或使用 self.dataset 如果存在
            "test": dgl.data.utils.Subset(self.g, np.array(test_idx)),
            "val": dgl.data.utils.Subset(self.g, np.array(val_idx))
        }
        
        os.makedirs(save_path, exist_ok=True)
        pickle.dump(splits, open(save_path + '/shadow_splits_%s_%s_%s'%(self.frac_list[0], self.frac_list[1], self.frac_list[2]), 'wb'))

        return splits

    def get_train(self):
        train_idx = self.splits["train"].indices
        train_g = self.g.subgraph(train_idx)
        if not 'features' in train_g.ndata:
            train_g.ndata['features'] = train_g.ndata['feat']
        if not 'labels' in train_g.ndata:
            train_g.ndata['labels'] = train_g.ndata['label']
        return train_g

    def get_test(self):
        test_idx = self.splits["test"].indices
        test_g = self.g.subgraph(test_idx)
        if not 'features' in test_g.ndata:
            test_g.ndata['features'] = test_g.ndata['feat']
        if not 'labels' in test_g.ndata:
            test_g.ndata['labels'] = test_g.ndata['label']
        return test_g

    def get_val(self, ratio = 1):
        val_idx = self.splits["val"].indices[:int(len(self.splits["val"].indices) * ratio)]    
        val_g = self.g.subgraph(val_idx)
        if not 'features' in val_g.ndata:
            val_g.ndata['features'] = val_g.ndata['feat']
        if not 'labels' in val_g.ndata:
            val_g.ndata['labels'] = val_g.ndata['label']
        return val_g

    def get_query(self, ratio = 1):
        query_idx = self.get_query_idx()
        query_g = self.g.subgraph(query_idx[:int(len(query_idx) * ratio)])
        if not 'features' in query_g.ndata:
            query_g.ndata['features'] = query_g.ndata['feat']
        if not 'labels' in query_g.ndata:
            query_g.ndata['labels'] = query_g.ndata['label']
        return query_g

    def get_train_idx(self):
        return self.splits['train'].indices.astype(np.int64)

    def get_test_idx(self):
        return self.splits['test'].indices.astype(np.int64)

    def get_valid_idx(self):
        return self.splits['val'].indices.astype(np.int64)
    
    def get_query_idx(self):
        return np.concatenate((self.splits['train'].indices, self.splits['val'].indices))

    def get_labels(self):
        unique_labels, counts = th.unique(self.g.ndata['labels'], return_counts=True)
        return unique_labels