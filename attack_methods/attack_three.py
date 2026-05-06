import torch
import torch.nn as nn
import torch.optim as optim
import logging
from utils.attack_util import generate_graph, slaps_structure_generation, adj_to_graph
import dgl

"""
STEALGNN Attack-Three + KNN图结构生成
"""
class AttackThree:
    def __init__(self, transductive, surrogate_model1, surrogate_model2, generator_model,structure_learner, target_model, n_classes, test_graph, test_idx, noise_dim, batch_size,\
                 connection, k, knn_metrics, thresholds, surrogate_lr, generator_lr,structure_lr, n_surrogate_steps, n_generator_steps, structure_iterations,  pos_mask_ratio, neg_mask_ratio,\
                 is_ogb, use_slaps,save_model, save_query,model_save_path, query_save_path, neg_model, log_detail, device):
        self.surrogate_model1 = surrogate_model1
        self.surrogate_model2 = surrogate_model2
        self.generator_model = generator_model
        self.structure_learner = structure_learner
        self.target_model = target_model

        self.transductive = transductive
        self.test_graph = test_graph
        self.test_idx = test_idx
        self.n_classes = n_classes
        self.noise_dim = noise_dim
        self.batch_size = batch_size
        self.connection = connection
        self.k = k
        self.knn_metrics = knn_metrics
        self.thresholds = thresholds
        self.query_count = 0
        self.log_detail = log_detail
        self.structure_iterations = structure_iterations
        self.pos_mask_ratio = pos_mask_ratio
        self.neg_mask_ratio = neg_mask_ratio
        self.is_ogb = is_ogb
        self.use_slaps = use_slaps

        self.generator_optimizer = optim.Adam(self.generator_model.parameters(), lr=generator_lr)
        self.surrogate_optimizer1 = optim.Adam(self.surrogate_model1.parameters(), lr=surrogate_lr)
        self.surrogate_optimizer2 = optim.Adam(self.surrogate_model2.parameters(), lr=surrogate_lr)
        self.structure_optimizer = optim.Adam(self.structure_learner.parameters(), lr=structure_lr) if self.use_slaps else None 

        self.best_accuracy_query_count = 0
        self.best_accuracy = 0
        self.best_fidelity_query_count = 0
        self.best_fidelity = 0

        self.criterion = nn.CrossEntropyLoss()
        self.n_surrogate_steps = n_surrogate_steps
        self.n_generator_steps = n_generator_steps
        self.device = device
        self.log_detail = log_detail

        self.save_model = save_model
        self.model_save_path = model_save_path
        self.save_query = save_query
        self.query_save_path = query_save_path
        self.neg_model = neg_model

    def train_generator(self, epoch):
        """
        训练生成器
        """
        self.generator_model.train()
        self.surrogate_model1.eval()
        self.surrogate_model2.eval()
        self.target_model.eval()

        total_loss = 0

        """
        训练替代模型n_generator_steps
        """
        for i in range(self.n_generator_steps):
            self.generator_optimizer.zero_grad()
            """
            生成fake_graph
            """
            z = torch.randn((self.batch_size, self.noise_dim)).to(self.device)
            fake_features = self.generator_model(z)
            
            if self.use_slaps:
                args = self.pos_mask_ratio, self.neg_mask_ratio, self.k, self.is_ogb, self.structure_iterations, self.log_detail
                fake_graph = slaps_structure_generation(args, fake_features.detach(), self.structure_learner, self.structure_optimizer, epoch, self.device) 
            else:
                fake_graph = generate_graph(fake_features, self.connection, self.k, self.knn_metrics, self.thresholds, self.device)
            
            fake_graph = fake_graph.to(self.device)

            """
            查询目标模型
            """
            surrogate_output1, _ = self.surrogate_model1(fake_graph, fake_graph.ndata['features'])
            surrogate_output2, _ = self.surrogate_model2(fake_graph, fake_graph.ndata['features'])

            """
            计算生成器损失梯度，反向传播
            """
            loss = -torch.mean(torch.std(torch.stack([surrogate_output1, surrogate_output2]), dim=0))
            loss.backward()

            self.generator_optimizer.step()
            total_loss += loss.item()
            if self.log_detail:
                msg = "Epoch: {} | Generator iteration: {} | Generator loss: {:.4f}".format(epoch, i, loss)
                logging.info(msg)

        return total_loss / self.n_generator_steps


    def train_surrogate(self, epoch):
        """
        训练替代模型
        """
        self.surrogate_model1.train()
        self.surrogate_model2.train()
        self.generator_model.eval()

        """
        随机生成生成器输入向量
        """
        z = torch.randn((self.batch_size, self.noise_dim)).to(self.device)  # Sample from random number generator
        fake = self.generator_model(z).detach()
        
        """
        生成图
        """
        if self.use_slaps:
            learned_adj = self.structure_learner.get_adj(fake)
            fake_graph = adj_to_graph(learned_adj, self.k, fake)
        else:
            fake_graph = generate_graph(fake, self.connection, self.k, self.knn_metrics, self.thresholds, self.device)
        fake_graph = fake_graph.to(self.device)

        """
        保存查询图
        """
        if self.save_query:
            dgl.save_graphs(self.query_save_path + '%s.graph' % (epoch), fake_graph)

        total_loss = 0
        """
        查询目标模型
        """
        with torch.no_grad():
            query_preds, _ = self.target_model(fake_graph, fake_graph.ndata['features'])
            self.query_count += 1
            query_labels = torch.argmax(query_preds, dim = 1)

        """
        训练替代模型n_surrogate_steps轮
        """
        for i in range(1, self.n_surrogate_steps+1):
            self.surrogate_optimizer1.zero_grad()
            self.surrogate_optimizer2.zero_grad()

            surrogate_output1, _ = self.surrogate_model1(fake_graph, fake_graph.ndata['features'])
            surrogate_output2, _ = self.surrogate_model2(fake_graph, fake_graph.ndata['features'])

            loss1 = self.criterion(surrogate_output1, query_labels)
            loss2 = self.criterion(surrogate_output2, query_labels)
            
            # Combine losses and backpropagate once
            combined_loss = loss1 + loss2
            combined_loss.backward()
            
            torch.nn.utils.clip_grad_norm_(self.surrogate_model1.parameters(), max_norm=1.0)
            torch.nn.utils.clip_grad_norm_(self.surrogate_model2.parameters(), max_norm=1.0)
            
            self.surrogate_optimizer1.step()
            self.surrogate_optimizer2.step()

            total_loss += combined_loss.item() / 2
            if self.log_detail:
                msg = "Epoch: {} | Surrogate iteration: {} | Surrogate loss: {:.4f}".format(epoch, i, combined_loss)
                logging.info(msg)

        """
        测试替代模型效果
        """
        target_preds, _ = self.target_model(self.test_graph, self.test_graph.ndata['features'])
        surrogate1_preds, _ = self.surrogate_model1(self.test_graph, self.test_graph.ndata['features'])
        surrogate2_preds, _ = self.surrogate_model2(self.test_graph, self.test_graph.ndata['features'])
        if self.transductive:
            target_test_labels = torch.argmax(target_preds[self.test_idx], dim = 1)
            surrogate1_test_labels = torch.argmax(surrogate1_preds[self.test_idx], dim = 1)
            surrogate2_test_labels = torch.argmax(surrogate2_preds[self.test_idx], dim = 1)
            groundtruth_labels = self.test_graph.ndata['labels'][self.test_idx]
        else:
            target_test_labels = torch.argmax(target_preds, dim = 1)
            surrogate1_test_labels = torch.argmax(surrogate1_preds, dim = 1)
            surrogate2_test_labels = torch.argmax(surrogate2_preds, dim = 1)
            groundtruth_labels = self.test_graph.ndata['labels']
        
        """
        记录替代模型的准确率和一致性
        """
        accuracy1 = (groundtruth_labels == surrogate1_test_labels).float().mean()
        fidelity1 = (target_test_labels == surrogate1_test_labels).float().mean()
        accuracy2 = (groundtruth_labels == surrogate2_test_labels).float().mean()
        fidelity2 = (target_test_labels == surrogate2_test_labels).float().mean()
        if self.log_detail:
            msg = "Epoch: {} | Query count: {} | Test accuracy: {:.4%} | Test fidelity {:.4%}".format(epoch, self.query_count, (accuracy1 + accuracy2) / 2, (fidelity1 + fidelity2) / 2)
            logging.info(msg)
        return total_loss / self.n_surrogate_steps, (accuracy1 + accuracy2) / 2, (fidelity1 + fidelity2) / 2

    def attack(self, num_queries):
        """
        执行num_queries轮攻击
        """
        for epoch in range(1, num_queries+1):
            gen_loss = self.train_generator(epoch)
            surr_loss, accuracy, fidelity = self.train_surrogate(epoch)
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

        return self.surrogate_model1, self.best_accuracy, self.best_fidelity, self.best_accuracy_query_count, self.best_fidelity_query_count

    def save_surrogate_model(self, is_fidelity = True):
        """
        保存准确率最高或一致性最高的模型
        """
        if is_fidelity:
            fidel_save_name = 'best_fidelity_negative_model' if self.neg_model else 'best_fidelity_surrogate_model'
            torch.save(self.surrogate_model1, self.model_save_path + fidel_save_name)
        else:
            acc_save_name = 'best_accuracy_negative_model' if self.neg_model else 'best_accuracy_surrogate_model'
            torch.save(self.surrogate_model1, self.model_save_path + acc_save_name)