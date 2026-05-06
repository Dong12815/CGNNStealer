import torch
import torch.nn as nn
import torch.optim as optim
import logging
import numpy as np
from utils.attack_util import generate_graph, contrastive_loss, contrastive_structure_generation, node_selection, node_sampling
from sklearn.neighbors import kneighbors_graph
import dgl
import random
from torch.utils.data import Dataset
from utils.memory import GraphMemory

"""
CGNNStealer方法
"""

class MyAttack:
    def __init__(self, transductive, surrogate_model, feature_generator, structure_generator, encoder, target_model, n_classes, unique_labels, test_graph, test_idx, noise_dim, batch_size,\
                 connection, k, knn_metrics, thresholds, surrogate_lr, feature_generator_lr, structure_generator_lr, encoder_lr, mask_rate, n_surrogate_steps,\
                    n_generator_steps, structure_iteration, anchor_update, anchor_update_steps, alpha, replay_every, use_contrastive, use_memory, use_selection, save_model,\
                     save_query,model_save_path, query_save_path, neg_model, log_detail, device):
        self.surrogate_model = surrogate_model
        self.feature_generator = feature_generator
        self.structure_generator = structure_generator
        self.encoder = encoder
        self.target_model = target_model

        self.transductive = transductive
        self.test_graph = test_graph
        self.test_idx = test_idx
        self.n_classes = n_classes
        self.unique_labels = unique_labels
        self.noise_dim = noise_dim
        self.batch_size = batch_size
        self.connection = connection
        self.k = k
        self.knn_metrics = knn_metrics
        self.thresholds = thresholds
        self.mask_rate = mask_rate
        self.query_count = 0
        self.anchor_update = anchor_update
        self.anchor_update_steps = anchor_update_steps
        self.alpha = alpha
        self.replay_every = replay_every

        self.use_contrastive = use_contrastive
        self.use_memory = use_memory 
        self.use_selection = use_selection
        
        self.save_model = save_model
        self.model_save_path = model_save_path
        self.save_query = save_query
        self.query_save_path = query_save_path
        self.neg_model = neg_model
        self.device = device

        self.feature_generator_optimizer = optim.Adam(self.feature_generator.parameters(), lr=feature_generator_lr)
        self.structure_generator_optimizer = optim.Adam(self.structure_generator.parameters(), lr=structure_generator_lr)
        self.surrogate_optimizer = optim.Adam(self.surrogate_model.parameters(), lr=surrogate_lr)
        self.encoder_optimizer = optim.Adam(self.encoder.parameters(), lr=encoder_lr)

        self.replay_memory = GraphMemory(self.n_classes, self.unique_labels, self.batch_size, self.device) if self.use_memory else None

        self.best_accuracy_query_count = 0
        self.best_accuracy = 0
        self.best_fidelity_query_count = 0
        self.best_fidelity = 0

        self.criterion = nn.CrossEntropyLoss()
        self.n_surrogate_steps = n_surrogate_steps
        self.n_generator_steps = n_generator_steps
        self.structure_iteration = structure_iteration
        
        self.log_detail = log_detail
    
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
            
            if self.use_contrastive:
                """
                使用contrastive方法生成图结构
                """
                args = self.k, epoch, self.knn_metrics, self.structure_iteration, self.mask_rate, self.anchor_update, self.anchor_update_steps, self.log_detail
                fake_graph = contrastive_structure_generation(args, fake_feature.detach(), self.structure_generator, self.encoder, self.structure_generator_optimizer, self.encoder_optimizer, self.device)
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
            记录日志，返回最优图
            """
            if self.log_detail:
                msg = "Epoch: {} | Feature generation iteration: {} | loss: {:.4f}".format(epoch, i, loss)
                logging.info(msg)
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
        # print(best_g)
        """
        保存查询图
        """
        if self.save_query:
            dgl.save_graphs(self.query_save_path + '%s.graph' % (epoch), best_g)

        """
        查询目标模型
        """
        with torch.no_grad():
            query_preds, _ = self.target_model(best_g, best_g.ndata['features'])
            self.query_count += 1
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

            """
            记录日志
            """
            if self.log_detail:
                msg = "Epoch: {} | Surrogate iteration: {} | Surrogate loss: {:.4f}".format(epoch, i, loss)
                logging.info(msg)

        return total_loss / self.n_surrogate_steps, query_labels, surrogate_embs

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

    def attack(self, num_queries):
        """
        执行num_queries轮攻击
        """
        for epoch in range(1, num_queries+1):
            gen_loss, best_g = self.train_generator(epoch)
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
                    if self.use_selection:
                        selected = node_selection(self.replay_memory, self.n_classes, self.unique_labels, query_labels, surrogate_embs, self.alpha, self.batch_size) 
                    else:
                        selected = node_sampling(self.replay_memory, self.n_classes, self.unique_labels, query_labels, self.batch_size)
                    """
                    更新replay memory
                    """
                    self.replay_memory.update(best_g.to(self.device), len(self.surrogate_model), selected, surrogate_embs)
                    
                    """
                    每隔relpay_every轮执行一次replay训练
                    """
                    if epoch % self.replay_every == 1:
                        r_loss = self.replay_train()
                        if self.log_detail:
                            msg = "----------------------Experience replay | loss: {:.4f}----------------------".format(r_loss)
                            logging.info(msg)

            """
            使用test_graph计算替代模型准确率和一致性
            """
            test_graph = self.test_graph.to(self.device)
            target_preds, _ = self.target_model(test_graph, test_graph.ndata['features'], avoid_detection = True)
            surrogate_preds, _ = self.surrogate_model(test_graph, test_graph.ndata['features'])
            if self.transductive:
                target_test_labels = torch.argmax(target_preds[self.test_idx], dim = 1)
                surrogate_test_labels = torch.argmax(surrogate_preds[self.test_idx], dim = 1)
                groundtruth_labels = self.test_graph.ndata['labels'][self.test_idx]
            else:
                target_test_labels = torch.argmax(target_preds, dim = 1)
                surrogate_test_labels = torch.argmax(surrogate_preds, dim = 1)
                groundtruth_labels = self.test_graph.ndata['labels']

            accuracy = (groundtruth_labels == surrogate_test_labels).float().mean()
            fidelity = (target_test_labels == surrogate_test_labels).float().mean()
            if self.log_detail:
                msg = "Epoch: {} | Query count: {} | Test accuracy: {:.4%} | Test fidelity {:.4%}".format(epoch, self.query_count, accuracy, fidelity)
                logging.info(msg)

            if accuracy > self.best_accuracy:
                self.best_accuracy = accuracy
                self.best_accuracy_query_count = self.query_count
                if self.save_model:
                    self.save_surrogate_model(False)
            if fidelity > self.best_fidelity:
                self.best_fidelity = fidelity
                self.best_fidelity_query_count = self.query_count
                if self.save_model:
                    self.save_surrogate_model(True)

        return self.surrogate_model, self.best_accuracy, self.best_fidelity, self.best_accuracy_query_count, self.best_fidelity_query_count

    def save_surrogate_model(self, is_fidelity = True):
        """
        保存准确率最高或一致性最高的模型
        """
        if is_fidelity:
            fidel_save_name = 'best_fidelity_negative_model' if self.neg_model else 'best_fidelity_surrogate_model'
            torch.save(self.surrogate_model, self.model_save_path + fidel_save_name)
        else:
            acc_save_name = 'best_accuracy_negative_model' if self.neg_model else 'best_accuracy_surrogate_model'
            torch.save(self.surrogate_model, self.model_save_path + acc_save_name)