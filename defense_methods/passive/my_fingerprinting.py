import torch.optim as optim
import numpy as np
from tqdm import tqdm
import copy
import pickle
import torch as th
import torch.nn as nn
import torch.nn.functional as F
import networkx as nx
from defense_models.my_fingerprinting_model import Node_Generator, Edge_Sampler, Value_Predictor
from utils.defense_util import inject_node, wire_edge, GraphEnv, GraphEnvv2
import dgl
import logging

class MyFingerprinting(object):
    def __init__(self, args, g, node_idx, device):
        self.device = device
        self.g = g
        self.node_idx = node_idx
        self.model_type = args.model_type

        self.dataset = args.dataset
        self.feature_size = args.feature_size
        self.n_classes = args.n_classes
        self.unique_labels = args.unique_labels
        self.encode_option = args.encode_option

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
            int(args.test_size*10), int(args.val_size*10), self.model_type, args.attack_type, args.target_model, args.target_gnn, args.target_num_layers, args.target_hidden_size, args.target_seed, args.negative_model, args.negative_gnn, args.negative_num_layers, args.negative_hidden_size, args.negative_seed)
        negative_name = "best_fidelity_negative_model"
        self.negative_model = th.load('{}/{}'.format(negative_path, negative_name), map_location=th.device('cpu'))
        self.negative_model = self.negative_model.to(device)
        self.negative_model.eval()

        """
        设置参数
        """
        self.repeat = args.repeat
        self.myfinger_hidden_size = args.myfinger_hidden_size
        self.myfinger_lr = args.myfinger_lr
        self.node_budget = args.node_budget
        self.edge_budget = args.edge_budget
        self.epochs = args.my_finger_epochs
        self.khop_feat = args.khop_feat
        self.gnn_dropout = args.gnn_dropout
        self.linear_dropout = args.linear_dropout
        self.patience = args.patience
        self.discount_factor = args.discount_factor
        self.accumulation_step = args.accumulation_step

    def generate_fingerprinting(self):
        """
        执行repeat轮次
        """
        for rep in range(self.repeat):
            logging.info('Currently Runing at {} Round'.format(str(rep)))
            """
            初始化图缓存
            """
            self.env = GraphEnv(self.n_classes, self.feature_size, self.g, self.node_idx, self.target_model, self.negative_model, self.positive_model, self.device)

            """
            创建节点生成器，边采样器和critic模型
            """
            self.node_generator = Node_Generator(self.feature_size, self.myfinger_hidden_size*2, encode_option = self.encode_option).to(self.device)
            self.edge_sampler = Edge_Sampler(self.feature_size, self.myfinger_hidden_size*2).to(self.device)
            self.value_predictor = Value_Predictor(self.feature_size, self.myfinger_hidden_size*2, self.gnn_dropout, self.linear_dropout).to(self.device)
            # self.value_predictor = Value_Predictor(self.feature_size, self.myfinger_hidden_size*2).to(self.device)

            optimizer = optim.Adam(list(self.node_generator.parameters()) + list(self.edge_sampler.parameters()) + list(self.value_predictor.parameters()), lr=self.myfinger_lr)
            
            logging.info('======= Budget Overview =======')
            logging.info('Dataset: {}'.format(self.dataset))
            logging.info('Node Budget: {:.1f}'.format(self.node_budget))
            logging.info('Edge Budget: {:.1f}'.format(self.edge_budget))
            logging.info('===============================')

            """
            早停参数
            """
            lowerest_acc = 100
            cnt = 0

            """
            存储最终结果
            """
            total_node_count = len(self.env.node_idx)
            final_success = 0
            self.best_solution = {}

            """
            训练epochs轮
            """

            for e in range(self.epochs):
                """
                total_success:已有的指纹节点数量
                step:当前执行步数
                unsolve_set:还未成为指纹的节点数量
                accumulated_ep_reward:整个episode的return
                solution:指纹样本

                """
                step = 0
                iters = 0
                unsolved_set = []
                accumulated_ep_reward = 0
                total_success = final_success
                solution = {}

                """
                打乱目标节点，开始执行插入
                """
                shuffled_indices = np.random.permutation(np.arange(len(self.env.node_idx)))
                pbar = tqdm(self.env.node_idx[shuffled_indices])

                for node_index in pbar:
                    
                    graph = copy.deepcopy(self.env.g).to(self.device)
                    
                    """
                    定义action概率和reward的缓存
                    """
                    self.action_buffer = []
                    self.reward_buffer = []

                    step += 1
                    iters += 1
                    """
                    定义节点特征和边的缓存
                    """
                    node_attribute_buffer = []
                    link_buffer = []

                    """
                    生成node_budget个节点
                    """
                    for _ in range(self.node_budget):
                        """
                        筛选node_index的k阶子图
                        """
                        sg, idx = dgl.khop_in_subgraph(graph, node_index, self.khop_feat)
                        """
                        生成节点
                        """
                        feature, num_feat, action_log_prob  = self.node_generator(sg, idx.item())
                        
                        """
                        计算特征损失
                        """

                        """
                        缓存新增的节点和边（第一条边连接到目标节点）
                        """
                        if e > 0:
                            node_attribute_buffer.append(feature.detach().cpu())
                            link_buffer.append([])
                        
                        """
                        连接新的边
                        """
                        for i in range(self.edge_budget):
                            """
                            第一条边连接到目标节点
                            """
                            if i == 0: 
                                previous_graph = graph.clone()
                                """
                                插入节点和边
                                """
                                graph = inject_node(graph, feature)

                                graph = wire_edge(graph, node_index)
                                edge_set = [node_index]
                                """
                                计算奖励函数
                                """
                                reward, success, t_label = self.env.get_reward(node_index, previous_graph, graph)
                                
                                """
                                缓存当前步骤的reward,state_value
                                """
                                self.reward_buffer.append(reward)

                                state_value = self.value_predictor(graph, node_index, t_label)
                                
                                self.action_buffer.append([action_log_prob, state_value])
                                dst = node_index
                            else:
                                """
                                连接新的边
                                """
                               
                                edge_dist, edge_log_prob = self.edge_sampler(graph, node_index, edge_set)
                                
                                """
                                计算新的state value，加入步骤队列
                                """                                
                               
                                state_value = self.value_predictor(graph, node_index, t_label)

                                """
                                累计熵值
                                """
                                self.action_buffer.append([edge_log_prob + action_log_prob, state_value])

                                """
                                计算reward
                                """
                                previous_graph = graph.clone()
                                dst = (edge_dist == 1).nonzero(as_tuple=True)[0][0]
                                graph = wire_edge(graph, dst)
                                
                                reward, success, t_label = self.env.get_reward(node_index, previous_graph, graph)
                                
                                self.reward_buffer.append(reward)
                                edge_set.append(dst)
                                
                            if e > 0:
                                link_buffer[-1].append(dst.item())

                            """
                            如果此时已添加的边数等于原图节点数，则跳出循环
                            """
                            if len(edge_set)-1 == graph.number_of_nodes():
                                break

                            """
                            如果此时目标节点已成为指纹，则跳出循环
                            """
                            if success:
                                break
                        """
                        成功次数加1
                        """
                        if success:
                            total_success += 1
                            break
                    
                    """
                    如果成功则添加至solution，否则加入unsolved set
                    """
                    if success and e > 0:
                        solution[node_index.item()] = {'node_feat': th.stack(node_attribute_buffer), 'edges': link_buffer, 'label': t_label}
                    else:
                        unsolved_set.append(node_index.item())
                    
                    if e > 0:
                        final_success = total_success

                    ep_reward = self.finish_episode(step, optimizer)
                    accumulated_ep_reward += ep_reward
                
                    cuurent_acc = (total_node_count-total_success)*100/ total_node_count
                    """
                    计算准确率
                    """
                    pbar.set_description('Epoch: {} | Total Success {} | Unsolving Set {} | Current Accuracy: {:.2f} ({}/{}) | Episode Reward: {:.2f}'.format(e+1,total_success, total_node_count-total_success, cuurent_acc, total_node_count-total_success, total_node_count, accumulated_ep_reward/iters))

                    for target_node, injected_data in solution.items():
                        """
                        将本轮成功的节点加入best_solution
                        """
                        self.best_solution[target_node] = injected_data
                
                """
                下一个epoch只关注未成功的节点
                """
                self.env.node_idx = np.array(unsolved_set)

                """
                早停机制
                """
                if e > 0:
                    if cuurent_acc < lowerest_acc:
                        lowerest_acc = cuurent_acc
                        cnt = 0
                    else:
                        cnt += 1
                
                if cnt == self.patience:
                    logging.info('Early Stopping. Current Accuracy is {:.2f}.'.format(lowerest_acc))
                    break
            
            with open(self.save_dir + 'my_fingerprinting_{}.pkl'.format(self.encode_option), 'wb') as handle:
                pickle.dump(self.best_solution, handle)

    def finish_episode(self, step, optimizer):
        R = 0
        eps = np.finfo(np.float32).eps.item()

        """
        policy_losses: 策略损失
        value_loss: 价值损失
        returns：奖励
        """
        policy_losses = []
        value_losses = []
        returns = []
        
        """
        计算每一步对应的return
        """
        for r in self.reward_buffer[::-1]:
            R = r + self.discount_factor * R
            returns.insert(0, R)
        returns = th.tensor(returns).to(self.device)
        """
        ep_reward：整个episode的奖励值
        """
        ep_reward = returns.sum().item()
        """
        标准化return
        """
        if len(returns) != 1:
            returns = (returns - returns.mean()) / (returns.std() + eps)

        for (log_prob, value), R in zip(self.action_buffer, returns):
            """
            计算每一步骤的advantage
            """
            advantage = R - value.item()

            """
            actor损失
            """ 
            policy_losses.append(-log_prob * advantage)

            """
            critic损失
            """
            value_losses.append(F.smooth_l1_loss(value, R))
        
        """
        汇总actor loss和critic loss
        """
        policy_loss = th.stack(policy_losses).mean()
        value_loss = th.stack(value_losses).mean()
        loss = policy_loss + value_loss
        
        """
        反向传播
        """
        loss.backward()

        if step % self.accumulation_step == 0:
            optimizer.step()
            optimizer.zero_grad()

        return ep_reward

class MyFingerprintingEvaluator(object):
    def __init__(self, args, g, node_idx, device):
        self.save_dir = args.data_save_path
        self.dataset = args.dataset
        self.model_type = args.model_type
        self.target_model_type = args.target_model
        self.target_hidden_size = args.target_hidden_size
        self.target_num_layers = args.target_num_layers
        self.g = g
        self.device = device
        self.node_idx = node_idx
        self.encode_option = args.encode_option

        """
        读取指纹
        """
        with open(self.save_dir+'my_fingerprinting_{}.pkl'.format(self.encode_option), 'rb') as file:
            self.fingerprinting = pickle.load(file)

        """
        生成指纹样本图
        """
        self.fp_graph = []
        self.fp_node_idx = []
        self.fp_labels = []
        """
        将生成的节点和边加入图中
        """
        if len(self.fingerprinting.keys()) > 200:
            for key in list(self.fingerprinting.keys())[:200]:
                graph = copy.deepcopy(self.g)
                for i in range(self.fingerprinting[key]['node_feat'].shape[0]):
                    graph = inject_node(graph, self.fingerprinting[key]['node_feat'][i].to(self.device))
                    for edge in self.fingerprinting[key]['edges'][i]:
                        graph = wire_edge(graph, edge) 
                self.fp_graph.append(graph)
                self.fp_node_idx.append(key)
                self.fp_labels.append(self.fingerprinting[key]['label'])
        else:
            for key in self.fingerprinting.keys():
                graph = copy.deepcopy(self.g)
                for i in range(self.fingerprinting[key]['node_feat'].shape[0]):
                    graph = inject_node(graph, self.fingerprinting[key]['node_feat'][i].to(self.device))
                    for edge in self.fingerprinting[key]['edges'][i]:
                        graph = wire_edge(graph, edge) 
                self.fp_graph.append(graph)
                self.fp_node_idx.append(key)
                self.fp_labels.append(self.fingerprinting[key]['label'])

    def detect(self, sus_model):
        sus_acc = 0
        sus_model = sus_model.to(self.device)
        sus_model.eval()

        target_labels = []
        sus_labels = []
        print(len(self.fp_graph))
        for i, g in enumerate(self.fp_graph):
            sus_logits, _ = sus_model(g, g.ndata['features'])
            sus_label = th.argmax(sus_logits[self.fp_node_idx[i]])
            target_labels.append(self.fp_labels[i])
            sus_labels.append(sus_label)

        target_labels = th.cat(target_labels)
        sus_labels = th.stack(sus_labels)
        sus_acc = (sus_labels == target_labels).sum().item()
        # print(th.nonzero(sus_labels == target_labels).squeeze())
        logging.info('Fingerprinting Acc of Current Model:{:.4f}'.format(sus_acc/len(self.fp_graph)*100))
        return sus_acc, len(self.fp_graph)



class MyFingerprintingv2(object):
    def __init__(self, args, g, node_idx, device):
        self.device = device
        self.g = g
        self.node_idx = node_idx
        self.model_type = args.model_type

        self.dataset = args.dataset
        self.feature_size = args.feature_size
        self.n_classes = args.n_classes
        self.unique_labels = args.unique_labels
        self.encode_option = args.encode_option
        self.threshold = args.my_threshold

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
        negative_layers = [2, 3]
        negative_hidden_size = [128, 256, 512]
        self.negative_models = []
        for layer in negative_layers:
            for hidden_size in negative_hidden_size:
                negative_path = '%s/%s/%s_%s_%s/%s/%s/%s_%s_%s_%s_%s/%s_%s_%s_%s_%s/' % (args.negative_path, args.dataset,int(args.train_size*10), \
                    int(args.test_size*10), int(args.val_size*10), self.model_type, args.attack_type,args.target_model, args.target_gnn, args.target_num_layers, args.target_hidden_size, args.target_seed, args.negative_model, args.negative_gnn, layer, hidden_size, args.negative_seed)
                negative_name = "best_fidelity_negative_model"
                negative_model = th.load('{}/{}'.format(negative_path, negative_name), map_location=th.device('cpu'))
                negative_model = negative_model.to(device)
                negative_model.eval()
                self.negative_models.append(negative_model)

        """
        设置参数
        """
        self.repeat = args.repeat
        self.myfinger_hidden_size = args.myfinger_hidden_size
        self.myfinger_lr = args.myfinger_lr
        self.node_budget = args.node_budget
        self.edge_budget = args.edge_budget
        self.epochs = args.my_finger_epochs
        self.khop_feat = args.khop_feat
        self.gnn_dropout = args.gnn_dropout
        self.linear_dropout = args.linear_dropout
        self.patience = args.patience
        self.discount_factor = args.discount_factor
        self.accumulation_step = args.accumulation_step

    def generate_fingerprinting(self):
        """
        执行repeat轮次
        """
        for rep in range(self.repeat):
            logging.info('Currently Runing at {} Round'.format(str(rep)))
            """
            初始化图缓存
            """
            self.env = GraphEnvv2(self.n_classes, self.feature_size, self.g, self.node_idx, self.target_model, self.negative_models, self.positive_model, self.threshold, self.device)

            """
            创建节点生成器，边采样器和critic模型
            """
            self.node_generator = Node_Generator(self.feature_size, self.myfinger_hidden_size*2, encode_option = self.encode_option).to(self.device)
            self.edge_sampler = Edge_Sampler(self.feature_size, self.myfinger_hidden_size*2).to(self.device)
            self.value_predictor = Value_Predictor(self.feature_size, self.myfinger_hidden_size*2, self.gnn_dropout, self.linear_dropout).to(self.device)
            # self.value_predictor = Value_Predictor(self.feature_size, self.myfinger_hidden_size*2).to(self.device)

            optimizer = optim.Adam(list(self.node_generator.parameters()) + list(self.edge_sampler.parameters()) + list(self.value_predictor.parameters()), lr=self.myfinger_lr)
            
            logging.info('======= Budget Overview =======')
            logging.info('Dataset: {}'.format(self.dataset))
            logging.info('Node Budget: {:.1f}'.format(self.node_budget))
            logging.info('Edge Budget: {:.1f}'.format(self.edge_budget))
            logging.info('===============================')

            """
            早停参数
            """
            lowerest_acc = 100
            cnt = 0

            """
            存储最终结果
            """
            total_node_count = len(self.env.node_idx)
            final_success = 0
            self.best_solution = {}

            """
            训练epochs轮
            """

            for e in range(self.epochs):
                """
                total_success:已有的指纹节点数量
                step:当前执行步数
                unsolve_set:还未成为指纹的节点数量
                accumulated_ep_reward:整个episode的return
                solution:指纹样本

                """
                step = 0
                iters = 0
                unsolved_set = []
                accumulated_ep_reward = 0
                total_success = final_success
                solution = {}

                """
                打乱目标节点，开始执行插入
                """
                shuffled_indices = np.random.permutation(np.arange(len(self.env.node_idx)))
                pbar = tqdm(self.env.node_idx[shuffled_indices])

                for node_index in pbar:
                    
                    graph = copy.deepcopy(self.env.g).to(self.device)
                    
                    """
                    定义action概率和reward的缓存
                    """
                    self.action_buffer = []
                    self.reward_buffer = []

                    step += 1
                    iters += 1
                    """
                    定义节点特征和边的缓存
                    """
                    node_attribute_buffer = []
                    link_buffer = []

                    """
                    生成node_budget个节点
                    """
                    for _ in range(self.node_budget):
                        """
                        筛选node_index的k阶子图
                        """
                        sg, idx = dgl.khop_in_subgraph(graph, node_index, self.khop_feat)
                        """
                        生成节点
                        """
                        feature, num_feat, action_log_prob  = self.node_generator(sg, idx.item())
                        
                        """
                        计算特征损失
                        """

                        """
                        缓存新增的节点和边（第一条边连接到目标节点）
                        """
                        if e > 0:
                            node_attribute_buffer.append(feature.detach().cpu())
                            link_buffer.append([])
                        
                        """
                        连接新的边
                        """
                        for i in range(self.edge_budget):
                            """
                            第一条边连接到目标节点
                            """
                            if i == 0: 
                                previous_graph = graph.clone()
                                """
                                插入节点和边
                                """
                                graph = inject_node(graph, feature)

                                graph = wire_edge(graph, node_index)
                                edge_set = [node_index]
                                """
                                计算奖励函数
                                """
                                reward, success, t_label = self.env.get_reward(node_index, previous_graph, graph)
                                
                                """
                                缓存当前步骤的reward,state_value
                                """
                                self.reward_buffer.append(reward)

                                state_value = self.value_predictor(graph, node_index, t_label)
                                
                                self.action_buffer.append([action_log_prob, state_value])
                                dst = node_index
                            else:
                                """
                                连接新的边
                                """
                               
                                edge_dist, edge_log_prob = self.edge_sampler(graph, node_index, edge_set)
                                
                                """
                                计算新的state value，加入步骤队列
                                """                                
                               
                                state_value = self.value_predictor(graph, node_index, t_label)

                                """
                                累计熵值
                                """
                                self.action_buffer.append([edge_log_prob + action_log_prob, state_value])

                                """
                                计算reward
                                """
                                previous_graph = graph.clone()
                                dst = (edge_dist == 1).nonzero(as_tuple=True)[0][0]
                                graph = wire_edge(graph, dst)
                                
                                reward, success, t_label = self.env.get_reward(node_index, previous_graph, graph)
                                
                                self.reward_buffer.append(reward)
                                edge_set.append(dst)
                                
                            if e > 0:
                                link_buffer[-1].append(dst.item())

                            """
                            如果此时已添加的边数等于原图节点数，则跳出循环
                            """
                            if len(edge_set)-1 == graph.number_of_nodes():
                                break

                            """
                            如果此时目标节点已成为指纹，则跳出循环
                            """
                            if success:
                                break
                        """
                        成功次数加1
                        """
                        if success:
                            total_success += 1
                            break
                    
                    """
                    如果成功则添加至solution，否则加入unsolved set
                    """
                    if success and e > 0:
                        solution[node_index.item()] = {'node_feat': th.stack(node_attribute_buffer), 'edges': link_buffer, 'label': t_label}
                    else:
                        unsolved_set.append(node_index.item())
                    
                    if e > 0:
                        final_success = total_success

                    ep_reward = self.finish_episode(step, optimizer)
                    accumulated_ep_reward += ep_reward
                
                    cuurent_acc = (total_node_count-total_success)*100/ total_node_count
                    """
                    计算准确率
                    """
                    pbar.set_description('Epoch: {} | Total Success {} | Unsolving Set {} | Current Accuracy: {:.2f} ({}/{}) | Episode Reward: {:.2f}'.format(e+1,total_success, total_node_count-total_success, cuurent_acc, total_node_count-total_success, total_node_count, accumulated_ep_reward/iters))

                    for target_node, injected_data in solution.items():
                        """
                        将本轮成功的节点加入best_solution
                        """
                        self.best_solution[target_node] = injected_data
                
                """
                下一个epoch只关注未成功的节点
                """
                self.env.node_idx = np.array(unsolved_set)

                """
                早停机制
                """
                if e > 0:
                    if cuurent_acc < lowerest_acc:
                        lowerest_acc = cuurent_acc
                        cnt = 0
                    else:
                        cnt += 1
                
                if cnt == self.patience:
                    logging.info('Early Stopping. Current Accuracy is {:.2f}.'.format(lowerest_acc))
                    break
            
            with open(self.save_dir + 'my_fingerprintingv2_{}.pkl'.format(self.encode_option), 'wb') as handle:
                pickle.dump(self.best_solution, handle)

    def finish_episode(self, step, optimizer):
        R = 0
        eps = np.finfo(np.float32).eps.item()

        """
        policy_losses: 策略损失
        value_loss: 价值损失
        returns：奖励
        """
        policy_losses = []
        value_losses = []
        returns = []
        
        """
        计算每一步对应的return
        """
        for r in self.reward_buffer[::-1]:
            R = r + self.discount_factor * R
            returns.insert(0, R)
        returns = th.tensor(returns).to(self.device)
        """
        ep_reward：整个episode的奖励值
        """
        ep_reward = returns.sum().item()
        """
        标准化return
        """
        if len(returns) != 1:
            returns = (returns - returns.mean()) / (returns.std() + eps)

        for (log_prob, value), R in zip(self.action_buffer, returns):
            """
            计算每一步骤的advantage
            """
            advantage = R - value.item()

            """
            actor损失
            """ 
            policy_losses.append(-log_prob * advantage)

            """
            critic损失
            """
            value_losses.append(F.smooth_l1_loss(value, R))
        
        """
        汇总actor loss和critic loss
        """
        policy_loss = th.stack(policy_losses).mean()
        value_loss = th.stack(value_losses).mean()
        loss = policy_loss + value_loss
        
        """
        反向传播
        """
        loss.backward()

        if step % self.accumulation_step == 0:
            optimizer.step()
            optimizer.zero_grad()

        return ep_reward

class MyFingerprintingEvaluatorv2(object):
    def __init__(self, args, g, node_idx, device):
        self.save_dir = args.data_save_path
        self.dataset = args.dataset
        self.model_type = args.model_type
        self.target_model_type = args.target_model
        self.target_hidden_size = args.target_hidden_size
        self.target_num_layers = args.target_num_layers
        self.g = g
        self.device = device
        self.node_idx = node_idx
        self.encode_option = args.encode_option

        """
        读取指纹
        """
        with open(self.save_dir+'my_fingerprintingv2_{}.pkl'.format(self.encode_option), 'rb') as file:
            self.fingerprinting = pickle.load(file)

        """
        生成指纹样本图
        """
        self.fp_graph = []
        self.fp_node_idx = []
        self.fp_labels = []
        """
        将生成的节点和边加入图中
        """
        if len(self.fingerprinting.keys()) > 200:
            for key in list(self.fingerprinting.keys())[:200]:
                graph = copy.deepcopy(self.g)
                for i in range(self.fingerprinting[key]['node_feat'].shape[0]):
                    graph = inject_node(graph, self.fingerprinting[key]['node_feat'][i].to(self.device))
                    for edge in self.fingerprinting[key]['edges'][i]:
                        graph = wire_edge(graph, edge) 
                self.fp_graph.append(graph)
                self.fp_node_idx.append(key)
                self.fp_labels.append(self.fingerprinting[key]['label'])
        else:
            for key in self.fingerprinting.keys():
                graph = copy.deepcopy(self.g)
                for i in range(self.fingerprinting[key]['node_feat'].shape[0]):
                    graph = inject_node(graph, self.fingerprinting[key]['node_feat'][i].to(self.device))
                    for edge in self.fingerprinting[key]['edges'][i]:
                        graph = wire_edge(graph, edge) 
                self.fp_graph.append(graph)
                self.fp_node_idx.append(key)
                self.fp_labels.append(self.fingerprinting[key]['label'])

    def detect(self, sus_model):
        sus_acc = 0
        sus_model = sus_model.to(self.device)
        sus_model.eval()

        target_labels = []
        sus_labels = []
        print(len(self.fp_graph))
        for i, g in enumerate(self.fp_graph):
            sus_logits, _ = sus_model(g, g.ndata['features'])
            sus_label = th.argmax(sus_logits[self.fp_node_idx[i]])
            target_labels.append(self.fp_labels[i])
            sus_labels.append(sus_label)

        target_labels = th.cat(target_labels)
        sus_labels = th.stack(sus_labels)
        sus_acc = (sus_labels == target_labels).sum().item()
        # print(th.nonzero(sus_labels == target_labels).squeeze())
        logging.info('Fingerprinting Acc of Current Model:{:.4f}'.format(sus_acc/len(self.fp_graph)*100))
        return sus_acc, len(self.fp_graph)
