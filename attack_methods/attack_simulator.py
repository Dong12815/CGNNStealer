import torch
import torch.nn as nn
import torch.optim as optim
import logging
import numpy as np
from attack_models.generator import FeatureGenerator
from attack_models.contrastive_generator import StructureGenerator, GraphEncoder
from attack_models.slaps_generator import StructureLearner
from models.mpnn import MPNN
from models.GraphMLP import GraphMLP
from utils.attack_util import generate_graph, contrastive_loss,slaps_structure_generation, contrastive_structure_generation, node_selection, node_sampling
from sklearn.neighbors import kneighbors_graph
import dgl
import random
from torch.utils.data import Dataset
from utils.memory import GraphMemory

"""
Simulator用于生成检测方法的测试数据，方法包括四种['my_attack', 'ablation_one', 'my_attack_competitive', 'my_attack_slaps']
"""

class MyAttackSimulator:
    def __init__(self, args, attack_method, target_model, save_path, device):
        self.device = device
        self.attack_method = attack_method
        self.save_path = save_path

        self.dataset = args.dataset
        self.feature_size = args.feature_size
        self.n_classes = args.n_classes
        self.unique_labels = args.unique_labels
        self.is_ogb = (self.dataset == 'ogbn-arxiv')

        self.noise_dim = args.eval_nz
        self.batch_size = args.eval_batch_size

        self.target_model = target_model.to(self.device)
    
    def model_initialization(self, args):
        """
        初始化替代模型
        """
        if args.surrogate_model == 'MPNN':
            self.surrogate_model = MPNN(self.feature_size, args.surrogate_hidden_size, self.n_classes, local_layers=args.surrogate_num_layers,
                in_dropout=args.in_dropout, dropout=args.dropout,
                heads=args.num_heads, pre_ln=args.pre_ln,
                bn=args.bn, res=args.res, ln=args.ln, jk=args.jk, attn_drop = args.attn_drop, use_attn_drop = args.use_attn_drop, gnn = args.gnn)
        else:
            self.surrogate_model = GraphMLP(self.feature_size, args.surrogate_hidden_size, self.n_classes, args.surrogate_num_layers, args.dropout)

        self.surrogate_optimizer = optim.Adam(self.surrogate_model.parameters(), lr=args.surrogate_lr)
        self.surrogate_model = self.surrogate_model.to(self.device)
        """
        如果是对抗式方法则再生成一个替代模型
        """
        if self.attack_method == 'my_attack_competitive':
            if args.surrogate_model == 'MPNN':
                self.surrogate_model2 = MPNN(self.feature_size, args.surrogate_hidden_size, self.n_classes, local_layers=args.surrogate_num_layers,
                    in_dropout=args.in_dropout, dropout=args.dropout,
                    heads=args.num_heads, pre_ln=args.pre_ln,
                    bn=args.bn, res=args.res, ln=args.ln, jk=args.jk, attn_drop = args.attn_drop, use_attn_drop = args.use_attn_drop, gnn = args.gnn)
            else:
                self.surrogate_model2 = GraphMLP(self.feature_size, args.surrogate_hidden_size, self.n_classes, args.surrogate_num_layers, args.dropout)
            
            self.surrogate_optimizer2 = optim.Adam(self.surrogate_model2.parameters(), lr=args.surrogate_lr)
            self.surrogate_model2 = self.surrogate_model2.to(self.device)

        """
        初始化生节点特征成器
        """
        self.feature_generator = FeatureGenerator(self.noise_dim, args.generator_dropout, self.feature_size)
        self.feature_generator = self.feature_generator.to(self.device)
        self.feature_generator_optimizer = optim.Adam(self.feature_generator.parameters(), lr=args.generator_lr)

        """
        初始化结构生成器
        """   
        if self.attack_method == 'my_attack_slaps':
            self.structure_generator = StructureLearner(args.slaps_layers, self.feature_size, self.feature_size, self.feature_size,\
                    self.feature_size, args.surrogate_hidden_size, self.feature_size, args.slaps_k, args.slaps_knn_metrics, 'relu', args.slaps_elu_i, False, args.slaps_mlp_act, args.slaps_dropout, args.slaps_dropout_adj)
            self.structure_generator = self.structure_generator.to(self.device)

            self.structure_generator_optimizer = optim.Adam(self.structure_generator.parameters(), lr=args.slaps_adj_lr)
        else:
            self.structure_generator =  StructureGenerator(args.contrastive_layers, self.feature_size, args.contrastive_k, args.knn_metrics, args.thresholds, args.contrastive_elu_i, args.contrastive_act)
            self.encoder = GraphEncoder(args.surrogate_num_layers, self.feature_size, args.surrogate_hidden_size, args.surrogate_hidden_size, args.surrogate_hidden_size, args.contrastive_dropout, args.contrastive_dropout_adj)
            self.structure_generator = self.structure_generator.to(self.device)
            self.encoder = self.encoder.to(self.device) 

            self.structure_generator_optimizer = optim.Adam(self.structure_generator.parameters(), lr=args.contrastive_generator_lr)
            self.encoder_optimizer = optim.Adam(self.encoder.parameters(), lr=args.contrastive_encoder_lr)

        self.criterion = nn.CrossEntropyLoss()

    def init_attack_configurations(self, args):
        self.n_surrogate_steps = args.s_step
        self.n_generator_steps = args.g_step
        self.structure_iteration = args.contrastive_iters
        
        self.alpha = args.alpha
        self.k = args.k
        self.knn_metrics = args.knn_metrics
        self.connection = args.connection
        self.thresholds = args.thresholds

        self.mask_rate = args.maskfeat_rate
        self.anchor_update = args.anchor_update
        self.anchor_update_steps = args.anchor_update_step
        
        self.pos_mask_ratio = args.pos_mask_ratio
        self.neg_mask_ratio = args.neg_mask_ratio

        self.replay_every = args.replay_every
        self.log_detail = False

        self.replay_memory = GraphMemory(self.n_classes, self.unique_labels, self.batch_size, self.device)
        """
        根据攻击方法的不同确定参数
        """
        if self.attack_method == 'my_attack':
            self.structure_method = 'cooperative'
            self.use_memory = True
            self.cooperative = True
        elif self.attack_method == 'my_attack_competitive':
            self.structure_method = 'cooperative'
            self.use_memory = True
            self.cooperative = False
        elif self.attack_method == 'ablation_one':
            self.structure_method = 'knn'
            self.use_memory = False
            self.cooperative = True
        elif self.attack_method == 'my_attack_slaps':
            self.structure_method = 'slaps'
            self.use_memory = True
            self.cooperative = True

        """
        初始化攻击模型
        """
        self.model_initialization(args)

    def train_generator(self, epoch):
        """
        训练节点生成器
        """
        self.feature_generator.train()
        self.structure_generator.train()
        self.surrogate_model.eval()

        
        best_g = None
        min_loss = float('inf')
        total_loss = 0
        
        """
        生成器随机输入向量和对应节点标签
        """
        z = torch.randn((self.batch_size, self.noise_dim)).to(self.device)
        labels = torch.randint(low=0, high=self.n_classes, size=(self.batch_size,)).to(self.device)

        """
        训练生成器n_generator_steps轮次
        """
        for i in range(self.n_generator_steps):            
            fake_feature = self.feature_generator(z)
            
            if self.structure_method == 'cooperative':
                """
                使用contrastive方法生成图结构
                """
                args = self.k, epoch, self.knn_metrics, self.structure_iteration, self.mask_rate, self.anchor_update, self.anchor_update_steps, self.log_detail
                fake_graph = contrastive_structure_generation(args, fake_feature.detach(), self.structure_generator, self.encoder, self.structure_generator_optimizer, self.encoder_optimizer, self.device)
                fake_graph = fake_graph.to(self.device)
            elif self.structure_method == 'slaps':
                args = self.pos_mask_ratio, self.neg_mask_ratio, self.k, self.is_ogb, self.structure_iteration, self.log_detail
                fake_graph = slaps_structure_generation(args, fake_feature.detach(), self.structure_generator, self.structure_generator_optimizer, epoch, self.device) 
                fake_graph = fake_graph.to(self.device)
            else:
                """
                使用KNN方法生成图结构
                """
                fake_graph = generate_graph(fake_feature, self.connection, self.k, self.knn_metrics, self.thresholds, self.device)
            
            """
            反向传播
            """
            self.feature_generator_optimizer.zero_grad()
            surrogate_preds, _ = self.surrogate_model(fake_graph, fake_graph.ndata['features'])
            loss = self.criterion(surrogate_preds, labels)
            loss.backward()
            self.feature_generator_optimizer.step()
            total_loss += loss.item()

            """
            回最优图
            """
            if i == 0:
                min_loss = loss.item()
                best_g = fake_graph
            else:
                if min_loss > loss.item():
                    min_loss = loss.item()
                    best_g = fake_graph
        best_g.ndata['features'] = best_g.ndata['features'].detach()

        return total_loss / self.n_generator_steps, best_g

    def train_surrogate(self, epoch, best_g):
        """
        训练替代模型
        """
        self.surrogate_model.train()
        self.feature_generator.eval()
        self.structure_generator.eval()
        self.target_model.eval()
        
        total_loss = 0
        best_g = best_g.to(self.device)

        """
        查询目标模型
        """
        with torch.no_grad():
            query_preds, _ = self.target_model(best_g, best_g.ndata['features'])
            query_labels = torch.argmax(query_preds, dim = 1)

        """
        训练替代模型n_surrogate_steps轮
        """
        for i in range(1, self.n_surrogate_steps+1):
            self.surrogate_optimizer.zero_grad()

            surrogate_preds, surrogate_embs = self.surrogate_model(best_g, best_g.ndata['features'])

            """
            计算分类损失，反向传播
            """
            loss = self.criterion(surrogate_preds, query_labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.surrogate_model.parameters(), max_norm=1.0)
            self.surrogate_optimizer.step()
            total_loss += loss.item()

        return total_loss / self.n_surrogate_steps, query_labels, surrogate_embs

    def train_double_surrogate(self, epoch, best_g):
        """
        训练替代模型
        """
        self.surrogate_model.train()
        self.surrogate_model2.train()
        self.feature_generator.eval()
        self.structure_generator.eval()
        
        total_loss = 0

        """
        查询目标模型
        """
        with torch.no_grad():
            query_preds, _ = self.target_model(best_g, best_g.ndata['features'])
            query_labels = torch.argmax(query_preds, dim = 1)
        
        """
        训练替代模型n_surrogate_steps轮
        """
        for i in range(1, self.n_surrogate_steps+1):
            self.surrogate_optimizer.zero_grad()
            self.surrogate_optimizer2.zero_grad()

            surrogate_preds1, surrogate_embs1 = self.surrogate_model(best_g, best_g.ndata['features'])
            surrogate_preds2, surrogate_embs2 = self.surrogate_model2(best_g, best_g.ndata['features'])
            
            """
            计算分类损失，反向传播
            """
            loss1 = self.criterion(surrogate_preds1, query_labels)
            loss2 = self.criterion(surrogate_preds2, query_labels)
            combined_loss = loss1 + loss2

            combined_loss.backward()

            torch.nn.utils.clip_grad_norm_(self.surrogate_model.parameters(), max_norm=1.0)
            torch.nn.utils.clip_grad_norm_(self.surrogate_model2.parameters(), max_norm=1.0)
            self.surrogate_optimizer.step()
            self.surrogate_optimizer2.step()
            total_loss += combined_loss.item() / 2

        return total_loss / self.n_surrogate_steps, query_labels, surrogate_embs1


    def replay_train(self):
        """
        执行回放训练
        """
        self.surrogate_model.train()
        surrogate_iter_loss = 0

        """
        采样回放训练图
        """
        train_g = self.replay_memory.train_set(self.batch_size)

        """
        训练n_surrogate_steps轮
        """
        for epoch in range(1, self.n_surrogate_steps+1):
            logits, _ = self.surrogate_model(train_g, train_g.ndata['features'])

            """
            计算分类损失，反向传播
            """
            loss_s = self.criterion(logits[train_g.ndata['train_mask']], train_g.ndata['labels'][train_g.ndata['train_mask']])
            surrogate_iter_loss += loss_s.item()
            self.surrogate_optimizer.zero_grad()
            loss_s.backward()
            torch.nn.utils.clip_grad_norm_(self.surrogate_model.parameters(), max_norm=1.0)
            self.surrogate_optimizer.step() 
        return surrogate_iter_loss / self.n_surrogate_steps

    def double_replay_train(self):
        """
        回放训练
        """
        self.surrogate_model.train()
        self.surrogate_model2.train()
        surrogate_iter_loss = 0
        train_g = self.replay_memory.train_set(self.batch_size)

        for epoch in range(self.n_surrogate_steps):
            self.surrogate_optimizer.zero_grad()
            self.surrogate_optimizer2.zero_grad()
            logits1, _ = self.surrogate_model(train_g, train_g.ndata['features'])
            logits2, _ = self.surrogate_model2(train_g, train_g.ndata['features'])
            
            
            loss_s1 = self.criterion(logits1[train_g.ndata['train_mask']], train_g.ndata['labels'][train_g.ndata['train_mask']])
            loss_s2 = self.criterion(logits2[train_g.ndata['train_mask']], train_g.ndata['labels'][train_g.ndata['train_mask']])
            combined_loss = loss_s1 + loss_s2
            combined_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.surrogate_model.parameters(), max_norm=1.0)
            torch.nn.utils.clip_grad_norm_(self.surrogate_model2.parameters(), max_norm=1.0)
            self.surrogate_optimizer.step() 
            self.surrogate_optimizer2.step() 
            surrogate_iter_loss += combined_loss.item() / 2
        return surrogate_iter_loss / self.n_surrogate_steps

    def attack(self, num_queries):
        """
        执行num_queries轮攻击
        """
        logging.info('-------------------Simulating {}---------------------'.format(self.attack_method))
        
        """
        保存图
        """
        attack_graph_seq = []
        
        for epoch in range(1, num_queries+1):
            gen_loss, best_g = self.train_generator(epoch)
            # print(best_g)
            attack_graph_seq.append(best_g)
            logging.info('-------------------Generate {} Graph---------------------'.format(epoch))
            
            if self.attack_method == 'my_attack_competitive':
                surr_loss, query_labels, surrogate_embs  = self.train_double_surrogate(epoch, best_g)
            else:
                surr_loss, query_labels, surrogate_embs  = self.train_surrogate(epoch, best_g)

            if self.use_memory:
                if epoch == 1:
                    """
                    初始化replay memory
                    """
                    print("init replay memory")
                    self.replay_memory.init_memory(len(self.surrogate_model), best_g.to(self.device), query_labels.detach(), surrogate_embs.detach())
                else:
                    """
                    执行节点筛选
                    """
                    selected = node_selection(self.replay_memory, self.n_classes, self.unique_labels, query_labels, surrogate_embs, self.alpha, self.batch_size) 
                    """
                    更新replay memory
                    """
                    self.replay_memory.update(best_g.to(self.device), len(self.surrogate_model), selected, surrogate_embs)
                    
                    """
                    每隔relpay_every轮执行一次replay训练
                    """
                    if epoch % self.replay_every == 1:
                        if self.attack_method == 'my_attack_competitive':
                            r_loss = self.double_replay_train()
                        else:
                            r_loss = self.replay_train()
        
        dgl.save_graphs(self.save_path + '{}.graph'.format(self.attack_method), attack_graph_seq)
        return attack_graph_seq