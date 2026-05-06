import argparse
import pickle
from torch.nn.utils.rnn import pad_sequence
from defense_models.encoder import SeatEncoder
from utils.defense_util import SeatDataset
import os
import warnings
import torch as th
import torch.nn.functional as F
from sklearn.model_selection import train_test_split
import logging
import torch.optim as optim
import numpy as np

warnings.filterwarnings('ignore')
os.environ["OMP_NUM_THREADS"] = '2'

"""
SEAT: Similarity Encoder by Adversarial Training for Detecting Model Extraction Attack Queries
"""
class SeatTrainer(object):
    def __init__(self, args, g, device):
        self.device = device
        self.model_type = args.model_type
        self.train_initialization(args, g)

    def train_initialization(self, args, g):
        self.load_data = args.load_data
        """
        数据集信息
        """
        self.feature_size = args.feature_size
        self.n_classes = args.n_classes
        self.unique_labels = args.unique_labels
        self.g = g
        """
        防御参数
        """
        self.delta = args.seat_delta
        self.bound = [-1, 1]
        self.m = 3.1622776601683795
        self.zero = th.zeros(1, device=self.device)
        self.mm = th.tensor(self.m * self.m).to(self.device)
        self.k_neighbors = args.target_num_layers
        self.mask_rate = args.seat_mask_rate
        self.epochs = args.seat_epochs
        self.train_ratio = args.seat_train_ratio
        
        self.org_graph = None
        self.neg_graph = None 
        self.pos_graph = None

        """
        加载目标模型
        """
        target_path = '%s/%s/%s_%s_%s/%s/%s_%s_%s_%s_%s' % (args.target_path, args.dataset,int(args.train_size*10), int(args.test_size*10), int(args.val_size*10),\
            args.model_type, args.target_model, args.target_gnn, args.target_num_layers, args.target_hidden_size, args.target_seed)
        target_name = "target_model"
        self.target_model = th.load('{}/{}'.format(target_path, target_name), map_location=th.device('cpu'))
        self.target_model = self.target_model.to(self.device)
        self.target_args = pickle.load(open('{}/{}'.format(target_path, "model_args"), 'rb'))

        """
        路径配置(模型路径和训练数据路径)
        """
        self.save_path = args.model_save_path
        os.makedirs(self.save_path, exist_ok=True)
        
        """
        防御数据保存路径
        """
        self.defense_data_path = args.data_save_path
        os.makedirs(self.defense_data_path, exist_ok=True)

        """
        保存模型参数
        """
        pickle.dump(args, open(self.save_path  + '/defense_args', 'wb'))

        """
        创建encoder
        """
        self.create_encoder(self.feature_size, args.encoder_hidden, args.encoder_layers,\
                         args.encoder_dropout, args.encoder_wd, args.encoder_lr)
        """
        生成训练数据集
        """
        self.create_encoder_dataset(args)


    def create_encoder(self, in_feats, n_hidden, n_layers, dropout, encoder_wd, encoder_lr):
        """
        创建编码器模型
        """
        self.encoder = SeatEncoder(in_feats, n_hidden, n_layers, dropout)
        self.encoder = self.encoder.to(self.device)
        self.optimizer = optim.Adam(self.encoder.parameters(), weight_decay = encoder_wd, lr= encoder_lr)
        self.criterion = th.nn.MSELoss(reduction="mean")

    def create_encoder_dataset(self, args):
        """
        创建encoder训练数据集
        """
        if self.load_data:
            with open(self.defense_data_path+'/org_graph.pkl', 'rb') as f1:
                self.org_graph = pickle.load(f1)
            with open(self.defense_data_path+'/neg_graph.pkl', 'rb') as f2:
                self.neg_graph = pickle.load(f2)
            with open(self.defense_data_path+'/pos_graph.pkl', 'rb') as f3:
                self.pos_graph = pickle.load(f3)
            self.org_graph = self.org_graph.to(self.device)
            self.neg_graph = self.neg_graph.to(self.device)
            self.pos_graph = self.pos_graph.to(self.device)
        else:
            data_processor = SeatDataset(args, self.target_model, self.g, self.device)
            self.org_graph, self.neg_graph, self.pos_graph = data_processor.create_encoder_dataset('my_attack')
            with open(self.defense_data_path+'/org_graph.pkl', 'wb') as f1:
                pickle.dump(self.org_graph.cpu(), f1)
            with open(self.defense_data_path+'/neg_graph.pkl', 'wb') as f2:
                pickle.dump(self.neg_graph.cpu(), f2)
            with open(self.defense_data_path+'/pos_graph.pkl', 'wb') as f3:
                pickle.dump(self.pos_graph.cpu(), f3)

    def train_detection_model(self):
        """
        训练检测模型
        """
        self.encoder.train()
        
        """
        获取图中可用节点
        """
        org_idx = th.nonzero(self.org_graph.ndata['train_mask']).squeeze(1).cpu()
        pos_idx = th.nonzero(self.pos_graph.ndata['train_mask']).squeeze(1).cpu()
        neg_idx = th.nonzero(self.neg_graph.ndata['train_mask']).squeeze(1).cpu()
        
        # print(org_idx)
        # print(pos_idx)
        # print(neg_idx)
        """
        将图划分为训练图和测试图
        """
        org_train_idx = org_idx[:int(org_idx.shape[0]*self.train_ratio)]
        org_test_idx = org_idx[int(org_idx.shape[0]*self.train_ratio):]
        pos_train_idx = pos_idx[:int(pos_idx.shape[0]*self.train_ratio)]
        pos_test_idx = pos_idx[int(pos_idx.shape[0]*self.train_ratio):]
        neg_train_idx = neg_idx[:int(neg_idx.shape[0]*self.train_ratio)]
        neg_test_idx = neg_idx[int(neg_idx.shape[0]*self.train_ratio):]

        """
        训练epochs轮
        """
        for epoch in range(1, 1+self.epochs):
            self.optimizer.zero_grad()
            embs = self.encoder(self.org_graph, self.org_graph.ndata['features'])
            embs_pos = self.encoder(self.pos_graph, self.pos_graph.ndata['features'])
            embs_neg = self.encoder(self.neg_graph, self.neg_graph.ndata['features'])

            """
            计算损失，反向传播
            """
            loss_pos = self.criterion(embs[org_train_idx], embs_pos[pos_train_idx])
            loss_neg = th.max(self.zero, self.mm - self.criterion(embs[org_train_idx], embs_neg[neg_train_idx]))[0]
            loss = loss_pos + loss_neg
            loss.backward()
            self.optimizer.step()
            logging.info("Epoch {} | Loss {:.5f}".format(epoch, loss))
            self.test_detection_model(org_train_idx, org_test_idx, neg_test_idx)

        self.encoder.eval()
        with th.no_grad():
            final_org_embs = self.encoder(self.org_graph, self.org_graph.ndata['features'])
            org_centroid = final_org_embs[org_train_idx].mean(dim=0)

        th.save(self.encoder, self.save_path + '/seat_defense_model')
        # th.save(self.encoder, self.save_path + '/seat_defense_model')
        th.save(org_centroid, self.save_path + '/org_centroid.pt') # 保存质心供Detector使用
        logging.info("Training Finished. Model and Centroid saved.")
                
            
    
    def test_detection_model(self, org_train_idx, org_test_idx, neg_test_idx):
        """
        测试检测模型
        """
        with th.no_grad():
            org_embs = self.encoder(self.org_graph, self.org_graph.ndata['features'])
            neg_embs = self.encoder(self.neg_graph, self.neg_graph.ndata['features'])
            org_train_embs = org_embs[org_train_idx]
            org_test_embs = org_embs[org_test_idx]
            neg_test_embs = neg_embs[neg_test_idx]

        # 计算正常训练样本的质心 (Centroid)
        org_centroid = org_train_embs.mean(dim=0)

        # 计算测试集到质心的 MSE 距离
        org_dists = ((org_test_embs - org_centroid) ** 2).mean(dim=1)
        neg_dists = ((neg_test_embs - org_centroid) ** 2).mean(dim=1)

        # 确定异常阈值 (tau)
        # train_dists = ((org_train_embs - org_centroid) ** 2).mean(dim=1)
        # tau = train_dists.max().item() * 1.2

        # org_alarms = 正常样本被误报为攻击的数量 (False Positives)
        org_alarms = (org_dists > self.delta).sum().item()
        # neg_alarms = 攻击样本被成功检测的数量 (True Positives)
        neg_alarms = (neg_dists > self.delta).sum().item()

        # 5. 计算指标
        denominator = neg_alarms + org_alarms
        precision = round(100.0 * neg_alarms / denominator, 3) if denominator > 0 else 0.0
        recall = round(100.0 * neg_alarms / neg_test_idx.shape[0], 3)
        
        correct_predictions = neg_alarms + (org_test_idx.shape[0] - org_alarms)
        total_test_samples = neg_test_idx.shape[0] + org_test_idx.shape[0]
        accuracy = round(100.0 * correct_predictions / total_test_samples, 3)
        
        logging.info("Result | Accuracy {:.5f} | Precision {:.5f} | Recall {:.5f}".format(accuracy, precision, recall))
        self.encoder.train()

class SeatDetector:
    def __init__(self, args, device):
        self.device = device
        self.model_type = args.model_type
        self.detect_initialization(args)

    def detect_initialization(self, args):
        """
        初始化检测器
        """
        self.model_path = args.defense_model_path
        
        # 1. 加载 Encoder
        self.encoder = th.load(self.model_path + '/seat_defense_model', map_location=th.device('cpu'))
        self.encoder = self.encoder.to(self.device)
        self.encoder.eval()
        
        # 加载质心
        self.org_centroid = th.load(self.model_path + '/org_centroid.pt', map_location=self.device)
        
        # 检测参数
        self.score_threshold = args.score_threshold
        self.tau = args.seat_delta 
        
        # 全局状态记录
        self.global_alarm_count = 0  
        self.global_query_count = 0

    def reset(self):
        self.global_alarm_count = 0
        self.global_query_count = 0

    def detect(self, g):
        """
        OOD 极速检测逻辑
        """
        g = g.to(self.device)
        
        # 提取特征
        with th.no_grad():
            embs = self.encoder(g, g.ndata['features'])

        # 计算每个节点到“正常质心”的距离
        dists = ((embs - self.org_centroid) ** 2).mean(dim=1)
        
        # 统计距离大于阈值 tau 的异常节点数量
        current_alarms = (dists > self.tau).sum().item()
        
        # 更新全局状态
        self.global_alarm_count += current_alarms
        self.global_query_count += g.num_nodes()

        alarm_flag = False
        
        # 计算全局恶意请求比例并报警
        malicious_ratio = float(self.global_alarm_count) / self.global_query_count
        # print(malicious_ratio)
        if malicious_ratio > (1.0 - self.score_threshold):
            alarm_flag = True

        return alarm_flag
    

