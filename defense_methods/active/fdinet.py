import argparse
import pickle
from torch.nn.utils.rnn import pad_sequence
from defense_models.classifier import BinaryClassifier
import torch.optim as optim
import os
import warnings
import torch as th
import torch.nn.functional as F
import torch.nn as nn
import numpy as np
from sklearn.model_selection import train_test_split
from utils.defense_util import SequencesDataset, collate_fn_no_pad, FdinetDataset
import logging
import pickle
from torch.utils.data import DataLoader

warnings.filterwarnings('ignore')
os.environ["OMP_NUM_THREADS"] = '2'

"""
FDINET: Protecting against DNN Model Extraction using Feature Distortion Index
"""
class FdinetTrainer(object):
    def __init__(self, args, g, device):
        self.device = device
        self.model_type = args.model_type
        self.load_data = args.load_data
        self.train_initialization(args, g)

    def train_initialization(self, args, g):
        """
        数据集信息
        """
        self.g = g
        self.feature_size = args.feature_size
        self.n_classes = args.n_classes
        self.unique_labels = args.unique_labels

        self.mask_rate = args.fdinet_mask_rate
        self.epochs = args.fdinet_epochs
        self.fdinet_hidden_size = args.fdinet_hidden_size
        self.fdinet_num_layers = args.fdinet_num_layers
        self.fdinet_dropout = args.fdinet_dropout
        self.fdinet_lr = args.fdinet_lr
        self.fdinet_wd = args.fdinet_wd
        self.fdinet_epochs = args.fdinet_epochs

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
        配置模型目录
        """
        self.save_path = args.model_save_path
        os.makedirs(self.save_path, exist_ok=True)

        """
        防御数据保存路径
        """
        self.defense_data_path = args.data_save_path
        os.makedirs(self.defense_data_path, exist_ok=True)

        """
        创建训练数据集
        """
        self.create_dataset(args)

        """
        创建模型
        """
        self.create_classifier()

    def create_dataset(self, args):
        """
        创建encoder训练数据集
        """
        if self.load_data:
            with open(self.defense_data_path+'/features.pkl', 'wb') as f1:
                total_features = pickle.load(f1)
            with open(self.defense_data_path+'/labels.pkl', 'wb') as f2:
                total_labels = pickle.load(f2)
        else:
            data_processor = FdinetDataset(args, self.target_model, self.g, self.device)
            self.anchor_set, total_features, total_labels = data_processor.create_dataset("my_attack")
            with open(self.defense_data_path+'/features.pkl', 'wb') as f1:
                pickle.dump(total_features.cpu(), f1)
            with open(self.defense_data_path+'/labels.pkl', 'wb') as f2:
                pickle.dump(total_labels.cpu(), f2)
        
        """
        创建dataloader
        """
        total_features = total_features.cpu()
        total_labels = total_labels.cpu()
        self.input_size = total_features.shape[1]

        X_train, X_test, y_train, y_test = train_test_split(
            total_features, total_labels, test_size=args.fdinet_test_size, random_state=42, stratify=total_labels
        )
        # print(X_train)
        train_dataset = SequencesDataset(X_train, y_train)
        test_dataset = SequencesDataset(X_test, y_test)

        self.train_loader = DataLoader(
                train_dataset,
                batch_size=args.fdinet_batch_size,
                shuffle=True
            )
        self.test_loader = DataLoader(
            test_dataset,
            batch_size=args.fdinet_batch_size,
            shuffle=False
        )

    def create_classifier(self):
        """
        创建分类器
        """
        self.classifier = BinaryClassifier(self.input_size, self.fdinet_hidden_size, self.fdinet_num_layers, self.fdinet_dropout)
        self.classifier = self.classifier.to(self.device)
        self.criterion = nn.BCELoss()  # 二分类交叉熵损失
        self.optimizer = optim.Adam(self.classifier.parameters(), lr=self.fdinet_lr, weight_decay=self.fdinet_wd)


    def train_detection_model(self):
        """
        训练fdinet_epochs轮次
        """
        for epoch in range(1, self.fdinet_epochs+1):
            self.classifier.train()
            epoch_losses = []
            
            for batch_X, batch_y in self.train_loader:
                # 前向传播
                X = th.stack(batch_X, dim = 1).to(self.device)
                batch_y = batch_y.to(self.device)
                outputs = self.classifier(X)
                loss = self.criterion(outputs, batch_y.unsqueeze(1).float())
                
                # 反向传播
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                
                epoch_losses.append(loss.item())
            
            # 记录训练损失
            avg_loss = np.mean(epoch_losses)
            
            logging.info("Epoch {} | Loss {:.5f}".format(epoch, avg_loss))

            self.test_detection_model()
            th.save(self.classifier, self.save_path + '/fdinet_defense_model')
            with open(self.save_path + '/anchor_graph', 'wb') as f:
                pickle.dump(self.anchor_set, f)

    def test_detection_model(self):
        self.classifier.eval()
        all_preds = []
        all_trues = []
        
        with th.no_grad():
            for batch_X, batch_y in self.test_loader:
                # 前向传播
                X = th.stack(batch_X, dim = 1).to(self.device)
                batch_y = batch_y.to(self.device)
                outputs = self.classifier(X)
                # print(outputs)
                all_preds.append((outputs >= 0.5).long().squeeze(1))
                all_trues.append(batch_y.to(self.device))
                
            all_preds = th.cat(all_preds, dim=0)
            all_trues = th.cat(all_trues, dim=0)
            
            tp = ((all_preds == 1) & (all_trues == 1)).float().sum() 
            fp = ((all_preds == 1) & (all_trues == 0)).float().sum()
            fn = ((all_preds == 0) & (all_trues == 1)).float().sum()
            tn = ((all_preds == 0) & (all_trues == 0)).float().sum()

            # 使用 epsilon 防止除以 0 导致 NaN
            eps = 1e-8
            
            acc = (all_preds == all_trues).float().mean()
            precision = tp / (tp + fp + eps)
            recall = tp / (tp + fn + eps)
            f1 = 2 * (precision * recall) / (precision + recall + eps)


            logging.info("Result | Accuracy {:.5f} | Precision {:.5f} | Recall {:.5f} | F1 {:.5f}".format(acc, precision, recall, f1))


class FdinetDetector:

    def __init__(self, args, device):
        self.device = device
        self.model_type = args.model_type
        self.n_classes = args.n_classes
        self.unique_labels = args.unique_labels
        self.detect_initialization(args)

    def detect_initialization(self, args):
        """
        fdinet参数
        """
        self.fdinet_sample_ratio = args.fdinet_sample_ratio
        self.fdinet_threshold = args.fdinet_threshold
        
        """
        加载classifer和锚点图
        """
        self.save_path = args.defense_model_path
        
        self.classifier = th.load(self.save_path + '/fdinet_defense_model', map_location=th.device('cpu'))
        self.classifier = self.classifier.to(self.device)
        self.classifier.eval() 
        
        with open(self.save_path + '/anchor_graph', 'rb') as f:
            self.anchor_set = pickle.load(f)
            
        """
        加载目标模型
        """
        target_path = '%s/%s/%s_%s_%s/%s/%s_%s_%s_%s_%s' % (args.target_path, args.dataset,int(args.train_size*10), int(args.test_size*10), int(args.val_size*10),\
            args.model_type, args.target_model, args.target_gnn, args.target_num_layers, args.target_hidden_size, args.target_seed)
        target_name = "target_model"
        self.target_model = th.load('{}/{}'.format(target_path, target_name), map_location=th.device('cpu'))
        self.target_model = self.target_model.to(self.device)
        self.target_args = pickle.load(open('{}/{}'.format(target_path, "model_args"), 'rb'))

    def detect(self, graph):
        graph = graph.to(self.device)

        """
        将查询图输入目标模型
        """
        with th.no_grad():
            logits, embs, inter_outputs = self.target_model(graph, graph.ndata['features'], True)
            
        labels = th.argmax(logits, dim=1)
        selected_nodes = {}

        for class_id in range(self.n_classes):
            total_nodes = th.where(labels == class_id)[0]
            sample_size = int(total_nodes.shape[0] * self.fdinet_sample_ratio)
    
            if sample_size > 0:
                selected_nodes[class_id] = total_nodes[th.randperm(total_nodes.shape[0])[:sample_size]].tolist()
            else:
                selected_nodes[class_id] = total_nodes[th.randperm(total_nodes.shape[0])[:1]].tolist()
        
       
        selected_outputs = dict(zip(np.array(self.unique_labels), [[] for _ in range(self.n_classes)]))

        for class_id, node_ids in selected_nodes.items():
            """
            拼接每个节点对应的中间输出
            """
            for node_id in node_ids:
                inter_embs = []
                for layer_output in inter_outputs:
                    inter_embs.append(layer_output[node_id])
                
                selected_outputs[class_id].append(th.cat(inter_embs, dim=0))

        selected_features = []

        for label, embs in selected_outputs.items():
            for emb in embs:
                """
                计算每个节点与锚点样本的 L2 范数
                """
                graph_dist_vector = []
                for anchor in self.anchor_set[label]:
                    dist = th.norm(emb - anchor, p=2)
                    graph_dist_vector.append(dist)
                selected_features.append(th.stack(graph_dist_vector))
        
        """
        获得分类器输入
        """
        selected_features = th.stack(selected_features, dim=0).to(self.device)

        with th.no_grad():
            outputs = self.classifier(selected_features)
        
        pred_labels = (outputs >= 0.5).long().squeeze(1)
        
        acc = (pred_labels == 1).float().mean().item()

        alarm = acc > self.fdinet_threshold

        return alarm