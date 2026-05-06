import torch.optim as optim
import numpy as np
from tqdm import tqdm
import copy
import pickle
import torch as th
import torch.nn as nn
import torch.nn.functional as F
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.utils import shuffle
from joblib import dump, load
import os
import networkx as nx
import dgl
import logging
from utils.defense_util import feature_engineering
from utils.dataset import GraphGallery
from defense_models.projection_head import ProjectionHead
from defense_models.classifier import BinaryClassifier

"""
GROVE: Ownership Verification of Graph Neural Networks using Embeddings
The architectures of negetive shadow model and target model are the same
The architectures of positive shadow model and target model are defferent
The positive shadow model are trained by a subgraph of original dataset (non overlapped with training graph of the target model)
Inductive
"""

class GROVE(object):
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
        self.grove_seed = args.grove_seed

        self.model_save_path = args.model_save_path
        
        """
        载入目标模型
        """
        target_path = '%s/%s/%s_%s_%s/%s/%s_%s_%s_%s_%s/' % (args.target_path, args.dataset,int(args.train_size*10), int(args.test_size*10), int(args.val_size*10), args.model_type, args.target_model,\
                     args.target_gnn, args.target_num_layers, args.target_hidden_size, args.target_seed)
        target_name = "target_model"
        self.target_model = th.load('{}/{}'.format(target_path, target_name), map_location=th.device('cpu'))
        self.target_model = self.target_model.to(device)
        self.target_hidden_size = args.target_hidden_size
        self.target_num_layers = args.target_num_layers
        self.target_model_type = args.target_model
        self.target_model.eval()

        """
        载入正影子模型
        """
        positive_path = '%s/%s/%s_%s_%s/%s/%s_%s_%s_%s_%s/' % (args.positive_path, args.dataset,int(args.train_size*10), \
            int(args.test_size*10), int(args.val_size*10), self.model_type, args.positive_model, args.positive_gnn, args.positive_num_layers, args.positive_hidden_size, args.positive_seed)
        positive_name = "positive_model"
        self.positive_model = th.load('{}/{}'.format(positive_path, positive_name), map_location=th.device('cpu'))
        self.positive_model = self.positive_model.to(device)
        self.positive_model.eval()
        
        """
        载入负影子模型
        """
        negative_path = '%s/%s/%s_%s_%s/%s/%s/%s_%s_%s_%s_%s/%s_%s_%s_%s_%s/' % (args.negative_path, args.dataset,int(args.train_size*10), \
            int(args.test_size*10), int(args.val_size*10), self.model_type, args.attack_type,args.target_model, args.target_gnn, args.target_num_layers, args.target_hidden_size, args.target_seed, args.negative_model, args.negative_gnn, args.negative_num_layers, args.negative_hidden_size, args.negative_seed)
        negative_name = "best_fidelity_negative_model"
        self.negative_model = th.load('{}/{}'.format(negative_path, negative_name), map_location=th.device('cpu'))
        self.negative_model = self.negative_model.to(device)
        self.negative_model.eval()
        
        projection_dim = 128
        grove_hidden_size = 256
        grove_num_layers = 3
        grove_dropout = 0.4
            
        # 创建映射头
        self.proj_target = ProjectionHead(args.target_hidden_size, projection_dim).to(self.device)
        self.projections = nn.ModuleDict()
        
        self.projections['64'] = ProjectionHead(64, projection_dim)
        self.projections['128'] = ProjectionHead(128, projection_dim)
        self.projections['256'] = ProjectionHead(256, projection_dim)
        self.projections['512'] = ProjectionHead(512, projection_dim)
        self.projections['1024'] = ProjectionHead(1024, projection_dim)
        self.projections = self.projections.to(device)
        
        self.proj_target = self.projections[str(args.target_hidden_size)]
        self.proj_positive = self.projections[str(args.positive_hidden_size)]
        self.proj_negative = self.projections[str(args.negative_hidden_size)]

        """
        创建分类器
        """
        self.classifier = BinaryClassifier(projection_dim, grove_hidden_size, grove_num_layers, grove_dropout)
        self.classifier = self.classifier.to(self.device)
        self.criterion = nn.BCELoss()  # 二分类交叉熵损失
        # self.optimizer = optim.Adam(list(self.classifier.parameters()) + list(self.proj_target.parameters()) + list(self.proj_surrogate.parameters()), lr=1e-3, weight_decay=5e-4)
        
        self.optimizer = optim.Adam(list(self.classifier.parameters()), lr=1e-3, weight_decay=5e-4)
        """
        导入数据
        """
        self.load_data()


    def load_data(self):
        """
        导入数据集
        """
        DATA_PATH = 'data_split/{}'.format(self.dataset)
        data_processor = GraphGallery(self.dataset, DATA_PATH, self.device, self.transductive, frac_list = [self.train_size, self.test_size, self.val_size])
        self.g = data_processor.g.to(self.device)
        train_idx = data_processor.get_train_idx()
        test_idx = data_processor.get_test_idx()
        val_idx = data_processor.get_valid_idx()
        self.train_idx = np.concatenate((train_idx, val_idx))
        self.test_idx = test_idx

    """
    训练二分类器
    """
    def train_binary_classfier(self, train_X, train_Y):
        epochs = 300
        for epoch in range(epochs):
            
            self.optimizer.zero_grad()      # 梯度清零
            outputs = self.classifier(train_X)    # 前向传播
            loss = self.criterion(outputs, train_Y)
            loss.backward()            # 反向传播
            self.optimizer.step()           # 更新参数
            
            if (epoch + 1) % 5 == 0:
                logging.info(f"Epoch [{epoch+1}/{epochs}], Loss: {loss:.4f}")

    """
    训练
    """
    def train_classfier(self):
        logging.info("Train binary classifier")
        self.classifier.train()

        if self.model_type == 'transductive':
            _, target_embs = self.target_model(self.g, self.g.ndata['features'])
            _, neg_shadow_embs = self.negative_model(self.g, self.g.ndata['features'])
            _, pos_shadow_embs = self.positive_model(self.g, self.g.ndata['features'])

            target_embs = target_embs.detach()
            neg_shadow_embs = neg_shadow_embs.detach()
            pos_shadow_embs = pos_shadow_embs.detach()

            train_pos_features = feature_engineering(self.proj_target(target_embs[self.train_idx]), self.proj_positive(pos_shadow_embs[self.train_idx])).detach()
            train_neg_features = feature_engineering(self.proj_target(target_embs[self.train_idx]), self.proj_negative(neg_shadow_embs[self.train_idx])).detach()
            test_pos_features = feature_engineering(self.proj_target(target_embs[self.test_idx]), self.proj_positive(pos_shadow_embs[self.test_idx])).detach()
            test_neg_features = feature_engineering(self.proj_target(target_embs[self.test_idx]), self.proj_negative(neg_shadow_embs[self.test_idx])).detach()

        else:
            train_g = self.g.subgraph(self.train_idx).to(self.device)
            test_g = self.g.subgraph(self.test_idx).to(self.device)

            _, target_train_embs = self.target_model(train_g, train_g.ndata['features'])
            _, neg_shadow_train_embs = self.negative_model(train_g, train_g.ndata['features'])
            _, pos_shadow_train_embs = self.positive_model(train_g, train_g.ndata['features'])

            _, target_test_embs = self.target_model(test_g, test_g.ndata['features'])
            _, neg_shadow_test_embs = self.negative_model(test_g, test_g.ndata['features'])
            _, pos_shadow_test_embs = self.positive_model(test_g, test_g.ndata['features'])

            target_train_embs = target_train_embs.detach()
            neg_shadow_train_embs = neg_shadow_train_embs.detach()
            pos_shadow_train_embs = pos_shadow_train_embs.detach()

            target_test_embs = target_test_embs.detach()
            neg_shadow_test_embs = neg_shadow_test_embs.detach()
            pos_shadow_test_embs = pos_shadow_test_embs.detach()

            train_pos_features = feature_engineering(self.proj_target(target_train_embs), self.proj_positive(pos_shadow_train_embs)).detach()
            train_neg_features = feature_engineering(self.proj_target(target_train_embs), self.proj_negative(neg_shadow_train_embs)).detach()
            test_pos_features = feature_engineering(self.proj_target(target_test_embs), self.proj_positive(pos_shadow_test_embs)).detach()
            test_neg_features = feature_engineering(self.proj_target(target_test_embs), self.proj_negative(neg_shadow_test_embs)).detach()

        """
        获取二分类器训练数据集
        """

        train_X = th.cat([train_pos_features, train_neg_features], dim=0)
        test_X = th.cat([test_pos_features, test_neg_features], dim=0)
        # 创建对应的标签，直接使用 torch.ones 和 torch.zeros
        pos_labels = th.zeros(train_pos_features.shape[0])
        neg_labels = th.ones(train_neg_features.shape[0])

        test_pos_labels = th.zeros(test_pos_features.shape[0])
        test_neg_labels = th.ones(test_neg_features.shape[0])

        train_Y = th.cat([pos_labels, neg_labels], dim=0)
        test_Y = th.cat([test_pos_labels, test_neg_labels], dim=0)

        train_Y = train_Y.long().to(self.device)
        test_Y = test_Y.long().to(self.device)

        # 打乱顺序 (Shuffle)
        # 生成一个随机排列的索引序列
        indices = th.randperm(len(train_X))

        # 使用索引重新排列 train_X 和 train_Y
        train_X = train_X[indices].to(self.device)
        train_Y = train_Y[indices].to(self.device)

        self.train_binary_classfier(train_X, train_Y.float().unsqueeze(1))

        with th.no_grad():
            test_outputs = self.classifier(test_X)
            test_predictions = (test_outputs > 0.5).long().squeeze(1)
           
        test_acc = (test_predictions == test_Y).sum() / test_predictions.shape[0]

        logging.info(f"Result | Accuracy : {test_acc}")

        """
        保存二分类器
        """
        th.save(self.classifier, self.model_save_path + '/grove_classifier')
        th.save(self.projections, self.model_save_path + '/grove_projection_head')

class GroveEvaluator(object):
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
        self.model_save_dir = args.model_save_path

        """
        载入目标模型
        """
        target_path = '%s/%s/%s_%s_%s/%s/%s_%s_%s_%s_%s/' % (args.target_path, args.dataset,int(args.train_size*10), int(args.test_size*10), int(args.val_size*10), args.model_type, args.target_model,\
                     args.target_gnn, args.target_num_layers, args.target_hidden_size, args.target_seed)
        target_name = "target_model"
        self.target_model = th.load('{}/{}'.format(target_path, target_name), map_location=th.device('cpu'))
        self.target_model = self.target_model.to(device)
        self.target_hidden_size = args.target_hidden_size
        self.target_num_layers = args.target_num_layers
        self.target_model_type = args.target_model
        self.target_model.eval()
        
        self.classifier = th.load(self.model_save_dir + '/grove_classifier', map_location=th.device('cpu'))
        self.projections = th.load(self.model_save_dir + '/grove_projection_head', map_location=th.device('cpu'))

        self.classifier = self.classifier.to(self.device)
        self.projections = self.projections.to(self.device)

        self.proj_target = self.projections[str(args.target_hidden_size)]

        # self.proj_target = self.proj_target.to(self.device)
        # self.proj_surrogate = self.proj_surrogate.to(self.device)

        self.classifier.eval()
        self.proj_target.eval()

        """
        导入数据集
        """
        self.load_data()


    def load_data(self):
        """
        导入数据集
        """
        DATA_PATH = 'data_split/{}'.format(self.dataset)
        data_processor = GraphGallery(self.dataset, DATA_PATH, self.device, self.transductive, frac_list = [self.train_size, self.test_size, self.val_size])
        self.g = data_processor.g.to(self.device)
        self.train_idx = data_processor.get_train_idx()
        test_idx = data_processor.get_test_idx()
        self.fp_idx = test_idx


    def detect(self, sus_model, hidden_size):
        """
        检测模型情况
        """
        self.proj_surrogate = self.projections[str(hidden_size)]
        sus_model = sus_model.to(self.device)
        self.target_model = self.target_model.to(self.device)

        sus_model.eval()
        self.target_model.eval()

        self.proj_target.eval()
        self.proj_surrogate.eval()

        if self.model_type == 'transductive':
            _, target_embs = self.target_model(self.g, self.g.ndata['features'])
            _, sus_embs = sus_model(self.g, self.g.ndata['features'])

            target_embs = target_embs.detach()
            sus_embs = sus_embs.detach()
            
            features = feature_engineering(self.proj_target(target_embs[self.fp_idx]), self.proj_surrogate(sus_embs[self.fp_idx])).detach()
        else:
            fp_g = self.g.subgraph(self.fp_idx).to(self.device)
            _, target_embs = self.target_model(fp_g, fp_g.ndata['features'])
            _, sus_embs = sus_model(fp_g, fp_g.ndata['features'])
            features = feature_engineering(self.proj_target(target_embs), self.proj_surrogate(sus_embs)).detach()

        surrogate_preds = self.classifier(features)

        # print(surrogate_preds)
        alarm_pecent = (surrogate_preds > 0.005).long().squeeze(1).sum().float() / surrogate_preds.shape[0]
        
        logging.info('Fingerprinting Acc of Suspective Model:{:.4f}'.format(alarm_pecent))
        return (surrogate_preds > 0.005).long().squeeze(1).sum().item(), surrogate_preds.shape[0]


