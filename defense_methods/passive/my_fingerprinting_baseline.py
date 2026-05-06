import torch.optim as optim
import numpy as np
from tqdm import tqdm
import copy
import pickle
import torch as th
import torch.nn as nn
import torch.nn.functional as F
import networkx as nx
from attack_models.generator import FeatureGenerator
from utils.attack_util import generate_graph
from utils.defense_util import inject_node, wire_edge, GraphEnv
import dgl
import logging

class MyFingerprintingBaseline(object):
    def __init__(self, args, device):
        self.device = device
        self.model_type = args.model_type

        self.dataset = args.dataset
        self.feature_size = args.feature_size
        self.n_classes = args.n_classes
        self.unique_labels = args.unique_labels
        self.log_detail = args.log_detail
        self.save_dir = args.data_save_path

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

        """
        设置参数
        """
        self.nz = args.nz
        self.generator = FeatureGenerator(args.nz, args.generator_dropout, self.feature_size).to(self.device)
        self.generator_optimizer = optim.Adam(self.generator.parameters(), lr=args.generator_lr)
        self.batch_size = args.batch_size
        self.thresholds = args.thresholds
        self.k = args.k
        self.knn_metrics = args.knn_metrics
        self.connection = args.connection
        self.generation_epochs = args.generation_epochs

    def generate_fingerprinting(self):
        """
        执行repeat轮次
        """
        self.best_g = None
        self.min_loss = 0.0

        self.generator.train()
        for epoch in range(self.generation_epochs):
            self.generator_optimizer.zero_grad()

            """
            生成fake_graph
            """
            z = th.randn((self.batch_size, self.nz)).to(self.device)
            fake_features = self.generator(z)

            fake_graph = generate_graph(fake_features, self.connection, self.k, self.knn_metrics, self.thresholds, self.device)
            fake_graph = fake_graph.to(self.device)

            """
            查询目标模型
            """
            target_preds, _ = self.target_model(fake_graph, fake_graph.ndata['features'])

            """
            查询影子模型
            """
            pos_preds, _ = self.positive_model(fake_graph, fake_graph.ndata['features'])
            neg_preds, _ = self.negative_model(fake_graph, fake_graph.ndata['features'])

            loss = F.cross_entropy(pos_preds, th.argmax(target_preds, dim = 1)) - F.cross_entropy(neg_preds, th.argmax(target_preds, dim = 1))

            self.generator_optimizer.step()
            # total_loss += loss.item()
            if self.log_detail:
                msg = "Epoch: {} | Generator loss: {:.4f}".format(epoch, loss)
                logging.info(msg)
            if epoch == 0:
                min_loss = loss.item()
                best_g = fake_graph
            else:
                if loss.item() < min_loss:
                    best_g = fake_graph

        dgl.save_graphs(self.save_dir + '/my_fingerprinting_baseline.graph', best_g.cpu())
        # return total_loss / self.n_generator_steps

class MyFingerprintingBaselineEvaluator(object):
    def __init__(self, args, device):
        self.device = device
        self.save_dir = args.data_save_path
        self.dataset = args.dataset
        self.model_type = args.model_type
        self.target_model_type = args.target_model
        self.target_hidden_size = args.target_hidden_size
        self.target_num_layers = args.target_num_layers

        """
        读取指纹
        """
        self.fingerprinting = dgl.load_graphs(self.save_dir+'/my_fingerprinting_baseline.graph')[0][0]
        self.fingerprinting = self.fingerprinting.to(self.device)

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

    def detect(self, sus_model):
        sus_acc = 0
        sus_model = sus_model.to(self.device)
        sus_model.eval()

        sus_preds, _ = sus_model(self.fingerprinting, self.fingerprinting.ndata['features'])
        target_preds, _ = self.target_model(self.fingerprinting, self.fingerprinting.ndata['features'])

        sus_acc = (th.argmax(sus_preds, dim = 1) == th.argmax(target_preds, dim = 1)).sum()

        logging.info('Fingerprinting Acc of Current Model:{:.4f}'.format(sus_acc/self.fingerprinting.num_nodes()))
        return sus_acc, self.fingerprinting.num_nodes()