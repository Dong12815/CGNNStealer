import torch
import torch.nn as nn
import torch.optim as optim
import logging
import dgl
from utils.attack_util import generate_graph, slaps_structure_generation, adj_to_graph
# from structure import generate_graph

"""
STEALGNN Attack-One + KNN图结构生成
"""
class AttackOne:
    def __init__(self, transductive, surrogate_model, generator_model, structure_learner, target_model, n_classes, test_graph, test_idx, noise_dim, batch_size,\
                 connection, k, knn_metrics, thresholds, surrogate_lr, generator_lr, structure_lr, n_surrogate_steps, n_generator_steps, structure_iterations,\
                  epsilon, num_directions, pos_mask_ratio, neg_mask_ratio, is_ogb, use_slaps,save_model, save_query,\
                  model_save_path, query_save_path, neg_model, log_detail,device):
        self.surrogate_model = surrogate_model
        self.generator_model = generator_model
        self.target_model = target_model
        self.device = device

        self.structure_learner = structure_learner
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
        self.epsilon = epsilon
        self.num_directions = num_directions
        self.structure_iterations = structure_iterations
        self.pos_mask_ratio = pos_mask_ratio
        self.neg_mask_ratio = neg_mask_ratio
        self.is_ogb = is_ogb
        self.use_slaps = use_slaps

        self.generator_optimizer = optim.Adam(self.generator_model.parameters(), lr=generator_lr)
        self.surrogate_optimizer = optim.Adam(self.surrogate_model.parameters(), lr=surrogate_lr)
        self.structure_optimizer = optim.Adam(self.structure_learner.parameters(), lr=structure_lr) if self.use_slaps else None

        self.best_accuracy_query_count = 0
        self.best_accuracy = 0
        self.best_fidelity_query_count = 0
        self.best_fidelity = 0

        self.criterion = nn.CrossEntropyLoss()
        self.n_surrogate_steps = n_surrogate_steps
        self.n_generator_steps = n_generator_steps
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
        self.surrogate_model.eval()
        self.target_model.eval()

        total_loss = 0

        """
        训练替代模型n_generator_steps
        """
        for i in range(1, self.n_generator_steps+1):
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
            with torch.no_grad():
                target_preds, _ = self.target_model(fake_graph, fake_graph.ndata['features'])
                self.query_count += 1

            """
            查询替代模型
            """
            surrogate_preds, _ = self.surrogate_model(fake_graph, fake_graph.ndata['features'])

            loss = -self.criterion(surrogate_preds, target_preds.argmax(dim=1))

            """
            零阶梯度估计
            """
            estimated_gradient = torch.zeros_like(fake_graph.ndata['features'])
            
            for _ in range(1, self.num_directions+1):
                u = torch.randn_like(fake_graph.ndata['features'])
                perturbed_features = fake_graph.ndata['features'] + self.epsilon * u
                
                perturbed_fake_graph = fake_graph.clone()
                perturbed_fake_graph.ndata['features'] = perturbed_features
                with torch.no_grad():
                    perturbed_target_preds, _ = self.target_model(perturbed_fake_graph, perturbed_fake_graph.ndata['features'])
                    self.query_count += 1
                    
                perturbed_surrogate_preds, _ = self.surrogate_model(perturbed_fake_graph, perturbed_fake_graph.ndata['features'])
                perturbed_loss = -self.criterion(perturbed_surrogate_preds, perturbed_target_preds.argmax(dim=1))
                
                estimated_gradient += (perturbed_loss - loss) / self.epsilon * u

            estimated_gradient /= self.num_directions
            fake_features.grad = estimated_gradient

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
        self.surrogate_model.train()
        self.generator_model.eval()

        """
        随机生成生成器输入向量
        """
        z = torch.randn((self.batch_size, self.noise_dim)).to(self.device)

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
            self.surrogate_optimizer.zero_grad()

            surrogate_preds, _ = self.surrogate_model(fake_graph, fake_graph.ndata['features'])
            loss = self.criterion(surrogate_preds, query_labels)
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.surrogate_model.parameters(), max_norm=1.0)
            self.surrogate_optimizer.step()

            total_loss += loss.item()
            if self.log_detail:
                msg = "Epoch: {} | Surrogate iteration: {} | Surrogate loss: {:.4f}".format(epoch, i, loss)
                logging.info(msg)
        
        """
        测试替代模型效果
        """
        test_graph = self.test_graph.to(self.device)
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
        
        """
        记录替代模型的准确率和一致性
        """
        accuracy = (groundtruth_labels == surrogate_test_labels).float().mean()
        fidelity = (target_test_labels == surrogate_test_labels).float().mean()
        # accuracy, fidelity = test_surrogate_model(self.dataset, self.dataset_name, self.target_model, self.surrogate_model)
        if self.log_detail:
            msg = "Epoch: {} | Query count: {} | Test accuracy: {:.4%} | Test fidelity {:.4%}".format(epoch, self.query_count, accuracy, fidelity)
            logging.info(msg)
        return total_loss / self.n_surrogate_steps, accuracy, fidelity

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