import torch
import torch.nn as nn
import torch.optim as optim
import logging

"""
使用目标模型训练图进行攻击
"""
class AttackZero:
    def __init__(self, transductive, surrogate_model, target_model, query_graph, test_graph, test_idx,\
                 surrogate_lr, n_surrogate_steps, save_model, model_save_path, neg_model, device):
        self.surrogate_model = surrogate_model
        self.target_model = target_model
        
        self.transductive = transductive
        self.test_graph = test_graph
        self.test_idx = test_idx
        self.query_graph = query_graph

        self.surrogate_optimizer = optim.Adam(self.surrogate_model.parameters(), lr=surrogate_lr)
        self.best_accuracy_query_count = 0
        self.best_accuracy = 0
        self.best_fidelity_query_count = 0
        self.best_fidelity = 0

        self.device = device
        self.criterion = nn.CrossEntropyLoss()
        self.n_surrogate_steps = n_surrogate_steps

        self.save_model = save_model
        self.model_save_path = model_save_path
        self.neg_model = neg_model

    def train_surrogate(self, epoch):
        """
        训练替代模型
        """
        self.surrogate_model.train()
        self.target_model.eval()
        
        """
        将图加载到GPU中
        """
        query_graph = self.query_graph.to(self.device)
        test_graph = self.test_graph.to(self.device)

        """
        查询目标模型
        """
        with torch.no_grad():
            query_preds, _ = self.target_model(query_graph, query_graph.ndata['features'])
            query_labels = torch.argmax(query_preds, dim = 1)

        total_loss = 0

        """
        训练n_surrogate_steps轮
        """
        for i in range(1, self.n_surrogate_steps+1):
            self.surrogate_optimizer.zero_grad()

            surrogate_preds, _ = self.surrogate_model(query_graph, query_graph.ndata['features'])
            loss = self.criterion(surrogate_preds, query_labels)
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.surrogate_model.parameters(), max_norm=1.0)
            self.surrogate_optimizer.step()

            total_loss += loss.item()
            msg = "Epoch: {} | Surrogate iteration: {} | Surrogate loss: {:.4f}".format(epoch, i, loss)
            logging.info(msg)

        """
        计算替代模型的准确率和一致性
        """
        target_preds, _ = self.target_model(test_graph, test_graph.ndata['features'])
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

        """
        记录日志，返回信息
        """
        msg = "Epoch: {} | Test accuracy: {:.4%} | Test fidelity {:.4%}".format(epoch, accuracy, fidelity)
        logging.info(msg)
        return total_loss / self.n_surrogate_steps, accuracy, fidelity

    def attack(self, num_queries):
        """
        执行攻击，攻击轮次等于num_queries
        """
        for epoch in range(1, num_queries+1):
            surr_loss, accuracy, fidelity = self.train_surrogate(epoch)
            if accuracy > self.best_accuracy:
                self.best_accuracy = accuracy
                if self.save_model:
                    self.save_surrogate_model(False)
            if fidelity > self.best_fidelity:
                self.best_fidelity = fidelity
                if self.save_model:
                    self.save_surrogate_model(True)

        """
        返回替代模型，最高准确率以及最高一致性
        """
        return self.surrogate_model, self.best_accuracy, self.best_fidelity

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