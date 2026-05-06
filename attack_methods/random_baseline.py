import torch
import torch.nn as nn
import torch.optim as optim
import logging
from utils.attack_util import generate_graph
import dgl

"""
使用随机生成图的baseline方法
"""
class RandomBaseline:
    def __init__(self, transductive, surrogate_model, generator_model, target_model, test_graph, test_idx, noise_dim, batch_size,\
                 connection, k, knn_metrics, thresholds, surrogate_lr, generator_lr, n_surrogate_steps, n_generator_steps, log_detail, save_model,\
                  save_query, model_save_path, query_save_path, neg_model, device):
        
        self.surrogate_model = surrogate_model
        self.generator_model = generator_model
        self.target_model = target_model
        
        self.transductive = transductive
        self.test_graph = test_graph
        self.test_idx = test_idx
        self.noise_dim = noise_dim
        self.batch_size = batch_size
        self.connection = connection
        self.k = k
        self.knn_metrics = knn_metrics
        self.thresholds = thresholds
        self.query_count = 0

        self.generator_optimizer = optim.Adam(self.generator_model.parameters(), lr=generator_lr)
        self.surrogate_optimizer = optim.Adam(self.surrogate_model.parameters(), lr=surrogate_lr)
        self.best_accuracy_query_count = 0
        self.best_accuracy = 0
        self.best_fidelity_query_count = 0
        self.best_fidelity = 0

        self.criterion = nn.CrossEntropyLoss()
        self.n_surrogate_steps = n_surrogate_steps
        self.n_generator_steps = n_generator_steps
        self.device = device

        self.save_model = save_model
        self.model_save_path = model_save_path
        self.save_query = save_query
        self.query_save_path = query_save_path
        self.neg_model = neg_model
        self.log_detail = log_detail

    def train_surrogate(self, epoch):
        """
        训练替代模型
        """
        self.target_model.eval()
        self.surrogate_model.train()
        self.generator_model.eval()

        """
        随机采样替代模型输入
        """
        z = torch.randn((self.batch_size, self.noise_dim)).to(self.device)

        """
        生成图数据
        """
        fake = self.generator_model(z).detach()
        fake_graph = generate_graph(fake, self.connection, self.k, self.knn_metrics, self.thresholds, self.device)
        fake_graph = fake_graph.to(self.device)
        # print(fake_graph)
        """
        查询目标模型
        """
        with torch.no_grad():
            query_preds, _ = self.target_model(fake_graph, fake_graph.ndata['features'])
            self.query_count += 1
            query_labels = torch.argmax(query_preds, dim = 1)

        """
        保存查询图
        """
        if self.save_query:
            dgl.save_graphs(self.query_save_path + '%s.graph' % (epoch), fake_graph)

        total_loss = 0

        """
        训练替代模型n_surrogate_steps轮
        """
        for i in range(1, self.n_surrogate_steps+1):
            self.surrogate_optimizer.zero_grad()

            """
            查询替代模型
            """
            surrogate_preds, _ = self.surrogate_model(fake_graph, fake_graph.ndata['features'])

            """
            反向传播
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

        """
        测试替代模型
        """
        test_graph = self.test_graph.to(self.device)
        target_preds, _ = self.target_model(test_graph, test_graph.ndata['features'])
        surrogate_preds, _ = self.surrogate_model(test_graph, test_graph.ndata['features'])

        """
        计算测试结果的准确率和一致性
        """
        if self.transductive:
            target_test_labels = torch.argmax(target_preds[self.test_idx], dim = 1)
            surrogate_test_labels = torch.argmax(surrogate_preds[self.test_idx], dim = 1)
            groundtruth_labels = test_graph.ndata['labels'][self.test_idx]
        else:
            target_test_labels = torch.argmax(target_preds, dim = 1)
            surrogate_test_labels = torch.argmax(surrogate_preds, dim = 1)
            groundtruth_labels = test_graph.ndata['labels']
        
        accuracy = (groundtruth_labels == surrogate_test_labels).float().mean()
        fidelity = (target_test_labels == surrogate_test_labels).float().mean()
        # accuracy, fidelity = test_surrogate_model(self.dataset, self.dataset_name, self.target_model, self.surrogate_model)

        """
        记录测试结果日志
        """
        msg = "Epoch: {} | Query count: {} | Test accuracy: {:.4%} | Test fidelity {:.4%}".format(epoch, self.query_count, accuracy, fidelity)
        logging.info(msg)
        return total_loss / self.n_surrogate_steps, accuracy, fidelity

    def attack(self, num_queries):
        """
        发动攻击
        """
        acc_save_name = 'best_accuracy_negative_model' if self.neg_model else 'best_accuracy_surrogate_model'
        fidel_save_name = 'best_fidelity_negative_model' if self.neg_model else 'best_fidelity_surrogate_model'

        for epoch in range(1, num_queries+1):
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
