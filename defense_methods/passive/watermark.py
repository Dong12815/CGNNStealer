import numpy as np
import torch as th
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
import pickle
from torch_geometric.utils import erdos_renyi_graph
import dgl
from train_target import train_transductive_target, train_inductive_target, evaluate_inductive_model, evaluate_transductive_model
import torch.optim as optim
import os
from utils.dataset import GraphGallery
import logging
from utils.target_util import create_target_model

# from dgl.dataloading.dataloader import enable_cpu_affinity

"""
Watermarking Graph Neural Networks based on Backdoor Attacks
"""

class BackdoorWatermark(object):
    def __init__(self, args, device):
        self.device = device
        self.feature_size = args.feature_size
        self.n_classes = args.n_classes
        self.unique_labels = args.unique_labels
        self.model_type = args.model_type
        self.transductive = args.transductive
        self.dataset = args.dataset
        self.train_size = args.train_size
        self.test_size = args.test_size
        self.val_size = args.val_size
        """
        载入目标模型
        """
        self.target_path = '%s/%s/%s_%s_%s/%s/%s_%s_%s_%s_%s/' % (args.target_path, args.dataset,int(args.train_size*10), int(args.test_size*10),\
             int(args.val_size*10), args.model_type, args.target_model, args.target_gnn, args.target_num_layers, args.target_hidden_size, args.target_seed)
        target_name = "target_model"
        self.target_model = th.load('{}/{}'.format(self.target_path, target_name), map_location=th.device('cpu'))
        self.target_model = self.target_model.to(device)
        self.target_args = pickle.load(open('{}/{}'.format(self.target_path, "model_args"), 'rb'))
        self.target_hidden_size = args.target_hidden_size
        self.target_num_layers = args.target_num_layers
        self.target_model_type = args.target_model

        """
        水印保存路径
        """
        self.save_dir = args.data_save_path

        """
        水印参数
        """
        self.pg = args.pg
        self.pr = args.pr
        self.num_wm_nodes = args.num_wm_nodes
        self.wm_train_ratio = args.wm_train_ratio

        """
        加载数据集
        """
        self.load_dataset()

    def load_dataset(self):
        """
        导入数据集
        """
        DATA_PATH = 'data_split/{}'.format(self.dataset)
        self.data_processor = GraphGallery(self.dataset, DATA_PATH, self.device, self.transductive, frac_list = [self.train_size, self.test_size, self.val_size])
        self.g = self.data_processor.g.to(self.device)

    def generate_watermark(self):
        """
        生成水印样本
        """
        wm_edge_index = erdos_renyi_graph(self.num_wm_nodes, self.pg, directed=False)
        wm_x = th.tensor(np.random.binomial(
            1, self.pr, size=(self.num_wm_nodes, self.feature_size)), dtype=th.float32)
        wm_y = th.tensor(np.random.randint(
            low=0, high=self.n_classes, size=self.num_wm_nodes), dtype=th.long)

        data = dgl.graph((wm_edge_index[0], wm_edge_index[1]), num_nodes=self.num_wm_nodes)
        data.ndata['features'] = wm_x
        data.ndata['labels'] = wm_y
        self.watermark = data

        self.merge_graph_and_watermark()
    
    """
    将水印样本并入原图
    """
    def merge_graph_and_watermark(self):
        logging.info("Merge graph and watermark")
        self.watermark = self.watermark.to(self.device)

        num_graph_nodes = self.g.number_of_nodes()
        num_wm_nodes = self.watermark.number_of_nodes()

        """
        获取原数据中的train_idx,test_idx,val_idx
        """
        train_idx = self.data_processor.get_train_idx()
        test_idx = self.data_processor.get_test_idx()
        val_idx = self.data_processor.get_valid_idx()
        
        """
        设置train_mask,val_mask和test_mask
        """
        train_mask = th.zeros(num_graph_nodes, dtype=th.bool)
        val_mask = th.zeros(num_graph_nodes, dtype=th.bool)
        test_mask = th.zeros(num_graph_nodes, dtype=th.bool)

        train_mask[train_idx] = True
        test_mask[test_idx] = True
        val_mask[val_idx] = True

        self.g.ndata['train_mask'] = train_mask.to(self.device)
        self.g.ndata['test_mask'] = test_mask.to(self.device)
        self.g.ndata['val_mask'] = val_mask.to(self.device)

        """
        计算各集合的节点数量
        """
        wm_train = int(num_wm_nodes * self.wm_train_ratio)

        """
        生成随机排列的节点索引
        """
        wm_indices = th.randperm(num_wm_nodes)

        """
        创建掩码张量
        """
        wm_train_mask = th.zeros(num_wm_nodes, dtype=th.bool)
        wm_val_mask = th.zeros(num_wm_nodes, dtype=th.bool)
        wm_test_mask = th.zeros(num_wm_nodes, dtype=th.bool)

        """
        为各集合分配节点
        """
        wm_train_mask[wm_indices[:wm_train]] = 1
        wm_val_mask[wm_indices[wm_train:]] = 1

        """
        将掩码添加到图数据中
        """
        self.watermark.ndata['train_mask'] = wm_train_mask.to(self.device)
        self.watermark.ndata['val_mask'] = wm_val_mask.to(self.device)
        self.watermark.ndata['test_mask'] = wm_test_mask.to(self.device)

        """
        确保水印图中的内容与原图一致
        """
        for key in self.g.ndata.keys():
            if key not in self.watermark.ndata:
                if key == 'norm':
                    # For 'norm', initialize with ones (assuming it's used for normalization)
                    self.watermark.ndata[key] = th.ones(
                        num_wm_nodes, 1, dtype=th.float32, device=self.device)
                else:
                    # For any other attributes, initialize with zeros
                    shape = (num_wm_nodes,) + self.g.ndata[key].shape[1:]
                    self.watermark.ndata[key] = th.zeros(
                        shape, dtype=self.g.ndata[key].dtype, device=self.device)
        # print(self.watermark)
        # print(self.g)
        # self.watermark.ndata['labels'] = self.watermark.nodes['_N'].data['labels'].to(th.int32)
        self.watermark = self.watermark.to(self.device)
        """
        合并原图和水印图
        """
        self.merged_graph = dgl.batch([self.g, self.watermark.to(self.device)])

        """
        更新水印掩码
        """
        wm_mask = th.zeros(num_graph_nodes + num_wm_nodes, dtype=th.bool, device=self.device)
        wm_mask[num_graph_nodes:] = True
        self.merged_graph.ndata['wm_mask'] = wm_mask

        """
        保存水印图
        """
        print(self.g)
        print(self.merged_graph)
        dgl.save_graphs(self.save_dir + '/watermark_graph.bin', [self.merged_graph])
        return self.merged_graph
    
    """
    重新训练目标模型
    """
    def retrain_target(self):
        logging.info("Retrain target model with watermark")
        train_idx = self.merged_graph.ndata['train_mask'].nonzero(as_tuple=True)
        test_idx = self.merged_graph.ndata['test_mask'].nonzero(as_tuple=True)
        val_idx = self.merged_graph.ndata['val_mask'].nonzero(as_tuple=True)
        loss_fcn = nn.NLLLoss()
        
        """
        创建水印模型
        """
        wm_target_model = create_target_model(self.target_args, self.feature_size, self.device)
        optimizer = optim.Adam(wm_target_model.parameters(), weight_decay = self.target_args.wd, lr=self.target_args.lr)
        
        SAVE_NAME = 'wm_target_model'
        if self.target_args.transductive:
            """
            以Transductive模式训练目标模型
            """
            train_transductive_target(wm_target_model, self.merged_graph, train_idx[0], val_idx[0], loss_fcn, optimizer, self.target_path, SAVE_NAME, self.target_args.num_epochs)
            wm_target_model = th.load(self.target_path+SAVE_NAME)
            test_acc, _ = evaluate_transductive_model(wm_target_model, self.merged_graph, test_idx[0], loss_fcn)
            logging.info('Test Acc:{:.4f}'.format(test_acc))
        else:
            """
            以Inductive模式训练目标模型
            """
            train_g = self.merged_graph.subgraph(train_idx[0]).to(self.device)
            test_g = self.merged_graph.subgraph(test_idx[0]).to(self.device)
            val_g = self.merged_graph.subgraph(val_idx[0]).to(self.device)

            train_inductive_target(wm_target_model, train_g, val_g, loss_fcn, optimizer, self.target_path, SAVE_NAME, self.target_args.num_epochs)
            wm_target_model = th.load(self.target_path+SAVE_NAME)
            test_acc, _ = evaluate_inductive_model(wm_target_model, test_g, loss_fcn)
            logging.info('Test Acc:{:.4f}'.format(test_acc))

        """
        分别获得原模型和水印模型的预测结果
        """
        target_preds, _ = self.target_model(self.merged_graph, self.merged_graph.ndata['features'])
        wm_target_preds, _ = wm_target_model(self.merged_graph, self.merged_graph.ndata['features'])
        target_labels = th.argmax(target_preds.detach(), dim = 1)
        wm_target_labels = th.argmax(wm_target_preds.detach(), dim = 1)
        
        wm_idx = th.nonzero(self.merged_graph.ndata['wm_mask'])
        test_eval_idx = th.nonzero(self.merged_graph.ndata['test_mask'])
        """
        计算水印模型的测试准确率和水印准确率
        """
        test_labels = self.merged_graph.ndata['labels'][test_eval_idx].squeeze(1)
        org_test_acc = (test_labels == target_labels[test_idx]).sum() / th.sum(self.merged_graph.ndata['test_mask']).item()
        org_wm_acc =  (self.merged_graph.ndata['labels'][wm_idx] == target_labels[wm_idx]).sum() / self.num_wm_nodes
        new_test_acc = (test_labels == wm_target_labels[test_idx]).sum() / th.sum(self.merged_graph.ndata['test_mask']).item()
        new_wm_acc = (self.merged_graph.ndata['labels'][wm_idx] == wm_target_labels[wm_idx]).sum() / self.num_wm_nodes

        logging.info('Test Acc of Original Model:{:.4f}, Watermark Acc of Original Model:{:.4f}'.format(org_test_acc, org_wm_acc))
        logging.info('Test Acc of Watermarked Model:{:.4f}, Watermark Acc of Watermarked Model:{:.4f}'.format(new_test_acc, new_wm_acc))


class WatermarkEvaluator(object):
    def __init__(self, args, device):
        self.save_dir = args.data_save_path
        self.feature_size = args.feature_size
        self.n_classes = args.n_classes
        self.device = device

        """
        载入水印目标模型
        """
        self.target_path = '%s/%s/%s_%s_%s/%s/%s_%s_%s_%s_%s/' % (args.target_path, args.dataset,int(args.train_size*10), int(args.test_size*10),\
             int(args.val_size*10), args.model_type, args.target_model, args.target_gnn, args.target_num_layers, args.target_hidden_size, args.target_seed)
        target_name = "wm_target_model"
        self.target_model = th.load('{}/{}'.format(self.target_path, target_name), map_location=th.device('cpu'))
        self.target_model = self.target_model.to(device)

        """
        读取水印
        """
        self.save_dir = args.data_save_path
        graph_name = self.save_dir + "watermark_graph.bin"
        graphs, _ = dgl.load_graphs(graph_name)
        self.watermark = graphs[0].to(self.device)


    def detect(self, sus_model):
        """
        检测模型情况
        """
        acc = 0
        wm_idx = th.nonzero(self.watermark.ndata['wm_mask'])
        """
        检查可疑模型
        """
        sus_model = sus_model.to(self.device)
        sus_model.eval()

        sus_preds, _ = sus_model(self.watermark, self.watermark.ndata['features'])
        sus_labels = th.argmax(sus_preds.detach(), dim = 1)

        sus_acc = (self.watermark.ndata['labels'][wm_idx] == sus_labels[wm_idx]).sum() / th.sum(self.watermark.ndata['wm_mask']).item()

        """
        检查目标模型
        """

        target_preds, _ = self.target_model(self.watermark, self.watermark.ndata['features'])
        target_labels = th.argmax(target_preds.detach(), dim = 1)

        target_acc = (self.watermark.ndata['labels'][wm_idx] == target_labels[wm_idx]).sum() / th.sum(self.watermark.ndata['wm_mask']).item()    
        
        logging.info('Watermark Acc of Target Model:{:.4f}'.format(target_acc))
        logging.info('Watermark Acc of Suspective Model:{:.4f}'.format(sus_acc))

        return (self.watermark.ndata['labels'][wm_idx] == target_labels[wm_idx]).sum().item(), th.sum(self.watermark.ndata['wm_mask']).item()