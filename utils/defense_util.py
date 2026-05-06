from tqdm import *
import dgl
import torch as th
import numpy as np
import networkx as nx
from sklearn.neighbors import kneighbors_graph
from defense_models.noise_generator import NoiseGenerator
from torch.utils.data import Dataset, DataLoader
import copy
import torch.nn.functional as F
import os
import random
from sklearn.model_selection import train_test_split
from utils.attack_util import generate_graph
import gc
from attack_methods.attack_simulator import MyAttackSimulator
# from defense_methods.active.my_detection import MyDetectionDetector
# from defense_methods.active.seat import SeatDetector
# from defense_methods.active.fdinet import FdinetDetector
# from defense_methods.active.prada import PradaDetector

"""
图生成函数：
empty_graph
knn_graph
cosine_similarity_graph
generate_graph
"""
def empty_graph(features):
    """
    生成包含0条边的空图
    """
    temp_g = nx.Graph()
    for nid in range(features.shape[0]):
        temp_g.add_node(nid)
    dgl_g = dgl.from_networkx(temp_g)
    dgl_g = dgl.add_self_loop(dgl_g)
    dgl_g =dgl_g
    dgl_g.ndata['features'] = features
    return dgl_g

def knn_graph(features, k, metric):
    """
    根据KNN计算特征相似度生成图结构
    """
    adj = kneighbors_graph(features.detach().cpu().numpy(), k, metric=metric)
    adj = np.array(adj.todense(), dtype=np.float32)
    adj += np.eye(adj.shape[0])
    adj = th.from_numpy(adj)
    src, dst = adj.nonzero(as_tuple=True)
    g = dgl.graph((src, dst))
    g = g
    g.ndata['features'] = features.cpu()
    return g

def cosine_similarity_graph(features, thresholds):
    """
    计算节点特征之间的cos相似度生成图结构
    """
    normalized_features = F.normalize(features, p=2, dim=1).detach().cpu()
    cosine_similarity_matrix = th.mm(normalized_features, normalized_features.T).numpy()
    adj = (cosine_similarity_matrix > thresholds).astype(int)
    adj = th.from_numpy(adj)
    src, dst = adj.nonzero(as_tuple=True)
    g = dgl.graph((src, dst))
    g.ndata['features'] = features.cpu()
    return g

def generate_graph(features, connection, k, knn_metrics, thresholds, device):
    """
    根据需求生成图数据
    """
    if connection == 'onlynodes':
        graph = empty_graph(features)
    elif connection == 'knn':
        graph = knn_graph(features, k, knn_metrics)
    elif connection == 'similarity':
        graph = cosine_similarity_graph(features, thresholds)
    else:
        return KeyError('Unknown connection type.')
    return graph.to(device)

"""
MyDetection方法：
collate_fn_no_pad
SequencesDataset类
MyDetectionDataset类
RLMemory类
"""

def collate_fn_no_pad(batch):
    """
    dataloader相关方法
    """
    batch_seqs = [item[0] for item in batch]
    batch_labels = [item[1] for item in batch]
    return batch_seqs, th.tensor(batch_labels, dtype=th.long)

class SequencesDataset(Dataset):
    """
    自定义序列数据集
    """
    def __init__(self, sequences, labels):
        self.sequences = sequences
        self.labels = labels

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        seq = self.sequences[idx]
        lbl = self.labels[idx]
        if isinstance(seq, str):
            raise TypeError(f"Sequence should be list[int], but received str: {seq}")
        return list(seq), int(lbl)

class MyDetectionDataset(object):
    def __init__(self, args, target_model, device):
        """
        目标模型配置
        """
        self.target_model = target_model
        self.target_gnn = args.target_gnn
        self.target_model_type = args.target_model
        self.target_hidden_size = args.target_hidden_size
        self.model_type = args.model_type
        self.target_num_layers = args.target_num_layers
        self.target_seed = args.target_seed

        """
        数据集参数
        """
        self.dataset = args.dataset
        self.unique_labels = args.unique_labels
        self.feature_size = args.feature_size
        self.n_classes = args.n_classes
        self.train_size = args.train_size
        self.test_size = args.test_size
        self.val_size = args.val_size

        self.defense_bins = args.defense_bins
        self.defense_original_size = args.defense_original_size
        self.defense_sample_size = args.defense_sample_size
        self.add_noise = args.add_noise
        self.defense_noise_ratio = args.defense_noise_ratio
        self.defense_positive_size = args.defense_positive_size
        self.defense_max_seq_length = args.defense_max_seq_length
        self.defense_min_seq_length = args.defense_min_seq_length
        self.defense_negative_clean_size = args.defense_negative_clean_size
        self.defense_negative_random_size = args.defense_negative_random_size

        self.batch_size = args.defense_batch_size
        self.feature_random = args.feature_random
        self.encode_option = args.encode_option

        """
        生成器参数
        """
        self.nz = args.nz
        self.generator_dropout = args.generator_dropout
        self.connection = args.connection
        self.k = args.k
        self.knn_metrics = args.knn_metrics
        self.thresholds = args.thresholds

        self.query_save_path = args.query_save_path
        self.device = device
        self.noise_generator = NoiseGenerator(self.nz, self.generator_dropout, self.feature_size).to(self.device)
        self.noise_generator.eval()

        """
        序列结果
        """
        self.adversarial_seq_embs = []
        self.random_seq_embs = []
        self.clean_seq_embs = []
        self.adversarial_seq_prepared = False
        self.clean_seq_prepared = False
        self.dataset_prepared = False
        self.sequences = []
        self.labels = []
        self.train_loader = None
        self.test_loader = None

    """
    为攻击序列添加噪声
    """
    def add_noise(self):
        new_adversarial_seq = []
        for seqs in self.adversarial_seq_embs:
            """
            计算需要插入的噪音比例
            """
            num_inserts = int(seqs.shape[0] * self.defense_noise_ratio)

            """
            根据编码方式初始化噪声嵌入
            """
            if self.encode_option == 0:
                noise_seq_embs = th.zeros(num_inserts, self.n_classes * self.target_hidden_size, device = self.device)
            elif self.encode_option == 1:
                noise_seq_embs = th.zeros(num_inserts, self.n_classes * (self.defense_bins + 1), device = self.device)
            else:
                noise_seq_embs = th.zeros(num_inserts, self.n_classes * (self.target_hidden_size + self.defense_bins + 1), device = self.device)

            """
            利用生成器生成随机噪声图，对其进行编码
            """
            for i in range(num_inserts):
                z = th.randn((self.batch_size, self.nz)).to(self.device)
                fake = self.noise_generator(z).detach()
                fake_graph = generate_graph(fake, self.connection, self.k, self.knn_metrics, self.thresholds, self.device)
                noise_seq_embs[i] = self.encode(fake_graph)
            indices = th.randperm(seqs.shape[0])[:num_inserts].sort().values

            """
            将噪声编码插入原编码序列中
            """
            result = seqs
            offset = 0 
            for i, idx in enumerate(indices):
                pos = idx + 1 + offset
                result = th.cat([
                    result[:pos],
                    noise_seq_embs[i:i+1], 
                    result[pos:]
                ], dim=0)
                offset += 1 

            new_adversarial_seq.append(result)

        self.adversarial_seq_embs = new_adversarial_seq

    """
    对序列进行编码
    """
    def encode(self, graph):
        """
        将图输入目标模型，获得节点分类logits和节点嵌入表示
        """
        graph = graph.to(self.device)
        logits, embs = self.target_model(graph, graph.ndata['features'])
        # print(embs.shape)
        embs = embs.detach()
        logits = logits.detach()

        """
        获得预测置信度
        """
        preds = th.softmax(logits, dim = 1)
        confidence = th.max(preds, dim = 1).values
        labels = th.argmax(logits, dim = 1)

        """
        初始化嵌入编码和置信度分布编码
        """
        hidden_size = embs.shape[1]
        confedence_dist_features = th.zeros(self.n_classes, self.defense_bins, device = self.device)
        class_dist_features = th.zeros(self.n_classes, device = self.device)
        emb_features = th.zeros(self.n_classes, hidden_size, device = self.device)

        """
        计算置信度分布特征
        """
        for label in range(self.n_classes):
            """
            获得分类标签为label的所有预测置信度
            """
            idx = (labels == label).nonzero().squeeze()
            confidence_idx = confidence[idx]
            if not confidence_idx.shape:
                confidence_idx = th.tensor([confidence_idx])
            
            """
            根据桶的数量获得置信度区间分布
            """
            if not confidence_idx.shape[0]:
                confidence_features = th.zeros(self.defense_bins).to(self.device)
            else:
                confidence_features = th.histc(confidence_idx, bins=self.defense_bins, min=0, max=1)
                confidence_features = confidence_features / confidence_idx.shape[0]
            confedence_dist_features[label] = confidence_features
        
        """
        获得置信度分布特征
        """
        confedence_dist_features = confedence_dist_features.view(-1)
        
        """
        计算分类结果数量特征
        """
        for label in range(self.n_classes):
            count = (labels == label).sum().item()
            class_dist_features[label] = count
        class_dist_features = class_dist_features / graph.num_nodes()
        
        """
        计算嵌入表示特征（两种方式：随机选择特征 OR 选择中心）
        """
        if self.feature_random:
            """
            随机选择若干节点作为嵌入表示特征的输入
            """
            selected = graph.nodes()[th.randperm(graph.num_nodes())[:self.n_classes]]
            for i, node in enumerate(selected):
                emb_features[i] = th.mean(embs[graph.successors(node)], dim=0)
        else:
            """
            随机在每个类别中选择靠近中心的若干节点作为嵌入表示特征的输入
            """
            for label in range(self.n_classes):
                idx = (labels == label).nonzero().squeeze()
                if not idx.shape:
                    idx = th.tensor([idx])
                if idx.shape[0]:
                    center = th.mean(embs[idx], dim=0) 
                    distances = th.cdist(embs[idx], center.unsqueeze(0))
                    closest_idx = th.argmin(distances).item()
                    emb_features[label] = th.mean(embs[graph.successors(closest_idx)], dim=0)

        emb_features = emb_features.view(-1)
        # print(emb_features.shape)
        """
        编码方式有三种：（1）嵌入表示特征；（2）置信度分布特征+分类结果数量特征；（3）嵌入表示特征+置信度分布特征+分类结果数量特征
        """
        if self.encode_option == 0:
            seq_embs = emb_features
        elif self.encode_option == 1:
            seq_embs = th.cat([confedence_dist_features, class_dist_features])
        else:
            seq_embs = th.cat([confedence_dist_features, class_dist_features, emb_features])
        
        return seq_embs
    
    """
    导入正常查询样本
    """
    def load_original_data(self, g, query_idx):
        """
        根据编码方式初始化正常样本编码
        """
        if self.encode_option == 0:
            seq_embs = th.zeros(self.defense_original_size, self.n_classes * self.target_hidden_size, device = self.device)
        elif self.encode_option == 1:
            seq_embs = th.zeros(self.defense_original_size, self.n_classes * (self.defense_bins + 1), device = self.device)
        else:
            seq_embs = th.zeros(self.defense_original_size, self.n_classes * (self.target_hidden_size + self.defense_bins + 1), device = self.device)
        
        """
        从query_idx中随机采样defense_sample_size个节点对其子图进行编码
        """
        for i in tqdm(range(self.defense_original_size)):
            sample_idx = np.random.choice(query_idx.cpu(), size=self.defense_sample_size, replace=False)
            sample_g = g.subgraph(sample_idx)
            if not 'features' in sample_g.ndata:
                sample_g.ndata['features'] = sample_g.ndata['feat']
            if not 'labels' in sample_g.ndata:
                sample_g.ndata['labels'] = sample_g.ndata['label']
            graph_embs = self.encode(sample_g)
            seq_embs[i] = graph_embs

        self.clean_seq_embs.append(seq_embs)
        self.clean_seq_prepared = True   

    """
    导入恶意查询样本
    """   
    def load_synthetic_data(self, graph_type):
        """
        查询合成图路径下的所有条目
        """
        query_save_path ='%s/%s/%s_%s_%s/%s/%s/%s_%s_%s_%s_%s/' % (self.query_save_path, self.dataset, int(self.train_size*10), int(self.test_size*10), int(self.val_size*10), self.model_type,\
            graph_type, self.target_model_type, self.target_gnn, self.target_num_layers, self.target_hidden_size, self.target_seed)
        entries = len(os.listdir(query_save_path))

        """
        确定编码规则（0代表仅使用嵌入表示，1代表仅使用置信度区间，2代表嵌入表示和置信度区间结合）
        """
        if self.encode_option == 0:
            seq_embs = th.zeros(entries, self.n_classes * self.target_hidden_size, device = self.device)
        elif self.encode_option == 1:
            seq_embs = th.zeros(entries, self.n_classes * (self.defense_bins + 1), device = self.device)
        else:
            seq_embs = th.zeros(entries, self.n_classes * (self.target_hidden_size + self.defense_bins + 1), device = self.device)

        """
        读取每个合成图对其进行编码
        """
        for i in tqdm(range(entries)):
            graph_name = query_save_path + f"{i+1}.graph"
            graphs, _ = dgl.load_graphs(graph_name)
            graph = graphs[0].to(self.device)
            graph_emb = self.encode(graph)
            # print(seq_embs.shape)
            # print(graph_emb.shape)
            seq_embs[i] = graph_emb

        if graph_type == 'random_baseline':
            """
            如果合成数据为随机图，则将其归为正常样本
            """
            self.random_seq_embs.append(seq_embs)
            self.clean_seq_prepared = True
        else:
            """
            如果合成数据为模型提取攻击序列图，则将其归为攻击样本
            """
            self.adversarial_seq_embs.append(seq_embs)
            self.adversarial_seq_prepared = True
            if self.add_noise:
                self.adversarial_seq_embs = self.add_noise()

    """
    创建数据集
    """
    def create_dataset(self):
        """
        确保正常样本序列和攻击样本序列均已准备就绪
        """
        assert self.clean_seq_prepared and self.adversarial_seq_prepared

        total_embs = []
        start = 0
        for seq_embs in self.adversarial_seq_embs:
            total_embs.append(seq_embs)
            len_steal_embs = seq_embs.shape[0]
            """
            如果添加噪声，则提高攻击序列数量
            """
            if self.add_noise:
                self.defense_positive_size = self.defense_positive_size + int(len_steal_embs * (self.defense_noise_ratio / (self.defense_noise_ratio + 1)))
            
            """
            确定正常序列开始节点和长度
            """
            random_steal_starts = random.sample(range(start, start + len_steal_embs - self.defense_max_seq_length + 1), self.defense_positive_size)
            steal_seq_lengths = np.random.randint(self.defense_min_seq_length, self.defense_max_seq_length + 1, size=self.defense_positive_size)

            for i in range(self.defense_positive_size):
                self.sequences.append(list(range(random_steal_starts[i], random_steal_starts[i] + steal_seq_lengths[i])))
                self.labels.append(1)
            start += len_steal_embs
        
        for seq_embs in self.random_seq_embs:
            """
            采样随机序列，确定随机序列开始节点和长度
            """
            total_embs.append(seq_embs)
            len_random_embs = seq_embs.shape[0]
            random_starts = random.sample(range(start, start + len_random_embs - self.defense_max_seq_length + 1), self.defense_negative_random_size)
            random_seq_lengths = np.random.randint(self.defense_min_seq_length, self.defense_max_seq_length + 1, size=self.defense_negative_random_size)

            for i in range(self.defense_negative_random_size):
                self.sequences.append(list(range(random_starts[i], random_starts[i] + random_seq_lengths[i])))
                self.labels.append(0)
            start += len_random_embs 

        for seq_embs in self.clean_seq_embs:
            """
            采样正常序列，确定正常序列开始节点和长度
            """
            total_embs.append(seq_embs)
            len_clean_embs = seq_embs.shape[0]
            random_clean_starts = random.sample(range(start, start + len_clean_embs - self.defense_max_seq_length + 1), self.defense_negative_clean_size)
            clean_seq_lengths = np.random.randint(self.defense_min_seq_length, self.defense_max_seq_length + 1, size=self.defense_negative_clean_size)

            for i in range(self.defense_negative_clean_size):
                self.sequences.append(list(range(random_clean_starts[i], random_clean_starts[i] + clean_seq_lengths[i])))
                self.labels.append(0)
            
            start += len_clean_embs 
            
        self.total_embs = th.cat(total_embs, dim = 0)
        self.dataset_prepared = True
        return self.total_embs.cpu(), self.sequences, self.labels

    def create_data_loader(self, test_size = 0.4):
        """
        将处理好的序列转为dataloader
        """
        assert self.dataset_prepared

        X_train, X_test, y_train, y_test = train_test_split(
            self.sequences, self.labels, test_size=test_size, random_state=42, stratify=self.labels
        )
        """
        将train，test以及val转为序列数据集，生成Dataloader
        """
        train_dataset = SequencesDataset(X_train, y_train)
        test_dataset = SequencesDataset(X_test, y_test)
        self.train_loader = DataLoader(
                train_dataset,
                batch_size=16,
                shuffle=True,
                collate_fn=collate_fn_no_pad,
                drop_last=True
            )
        self.test_loader = DataLoader(
            test_dataset,
            batch_size=16,
            shuffle=False,
            collate_fn=collate_fn_no_pad,
            drop_last=True
        )

        return self.train_loader, self.test_loader

class RLMemory:
    def __init__(self):
        self.inputs = []
        self.prob_factors = []
        self.masks = []  
        self.actions = []
        self.log_probs = []
        self.rewards = []
        self.dones = []
        self.state_values = []

        self.advantages = [] 
        self.returns = []
    
    def clear(self):
        self.inputs = []
        self.prob_factors = []
        self.masks = []  
        self.actions = []
        self.log_probs = []
        self.rewards = []
        self.dones = []
        self.state_values = []

        self.advantages = [] 
        self.returns = []

def compute_returns_and_advantages(memory, gamma=0.99, lam=0.95):
    """
    计算返回值和优势值
    """
    # 从memory中读取信息
    # print(memory.rewards)
    rewards = th.cat(memory.rewards, dim=0)
    dones = th.cat(memory.dones, dim=0)
    masks = th.cat(memory.masks, dim=0)
    state_values = th.cat(memory.state_values, dim=0)
    batch_size, max_seq_len = rewards.size()

    """
    获得每个时刻对应下一时刻的state_value
    """
    next_state_values = th.zeros_like(state_values)
    next_state_values[:, :-1] = state_values[:, 1:]
    next_state_values[:, -1] = 0

    returns = th.zeros_like(rewards)
    advantages = th.zeros_like(rewards)

    """
    临时变量，整个batch在对应某时刻的return和advantage
    """
    running_return = th.zeros(batch_size, device=rewards.device)
    running_advantage = th.zeros(batch_size, device=rewards.device)

    """
    从序列尾向序列头计算
    """
    for t in reversed(range(max_seq_len)):
        mask_t = masks[:, t]
        reward_t = rewards[:, t]
        done_t = dones[:, t]
        value_t = state_values[:, t].squeeze(-1)          # 当前状态价值 V(s_t)
        next_value_t = next_state_values[:, t].squeeze(-1)  # 下一状态价值 V(s_{t+1})
        
        """
        计算时刻t的td error
        """
        td_error = reward_t + gamma * next_value_t * (1 - done_t) - value_t
        td_error *= mask_t

        """
        计算时刻t的return
        """
        running_return = reward_t + gamma * running_return * (1 - done_t)
        running_return *= mask_t 
        returns[:, t] = running_return

        """
        计算时刻t的advantage
        """
        running_advantage = td_error + gamma * lam * running_advantage * (1 - done_t)
        running_advantage *= mask_t
        advantages[:, t] = running_advantage

    memory.returns = returns
    memory.advantages = advantages

def custom_reward_function(predicted, label, predicted_distribution=None):
    """
    计算奖励值
    """
    reward = 0.0
    if predicted_distribution is not None:
        if predicted_distribution > 0.90:
            reward += -8.0
    if predicted == 1 and label == 0:
        reward += -22.0
    if predicted == 0 and label == 1:
        reward += -18.0
    if predicted == 1 and label == 1:
        reward += 16.0
    if predicted == 0 and label == 0:
        reward += 16.0
    return reward

"""
Prada方法
l2_dist
mean_dif_std
"""
def l2_dist(np1, np2):
    """
    计算l2距离
    """
    return np.sqrt(np.sum((np1 - np2) ** 2))

def mean_dif_std(arr):
    """
    计算均值和标准差之间的距离
    """
    return arr.mean() - arr.std()

def reject_outliers(data, m=2):
    """
    基于标准差筛选分布外的数据
    """
    return data[abs(data - np.mean(data)) < m * np.std(data)]

"""
Seat methods
get_seat_feat_mask
SeatDataset类
""" 
def get_seat_feat_mask(features, mask_rate):
    """
    创建数据增强掩码
    """
    feat_node = features.shape[1]
    mask = th.zeros(features.shape)
    samples = np.random.choice(feat_node, size=int(feat_node * mask_rate), replace=False)
    mask[:, samples] = 1
    return mask

class SeatDataset(object):
    def __init__(self, args, target_model, g, device):
        """
        数据集参数
        """
        self.dataset = args.dataset
        self.n_classes = args.n_classes
        self.unique_labels = args.unique_labels
        self.g = g
        self.train_size = args.train_size
        self.test_size = args.test_size
        self.val_size = args.val_size

        """
        查询样本参数
        """
        self.query_save_path = args.query_save_path
        self.k_neighbors = args.target_num_layers
        self.graph_type = args.attack_type
        self.graph_count = args.graph_count

        """
        目标模型参数
        """
        self.target_model = target_model
        self.model_type = args.model_type
        self.target_model_type = args.target_model 
        self.target_gnn = args.target_gnn
        self.target_num_layers = args.target_num_layers
        self.target_hidden_size = args.target_hidden_size
        self.target_seed = args.target_seed

        """
        掩码参数
        """
        self.mask_rate = args.seat_mask_rate

        """
        数据集处理结果
        """
        self.neg_sub_graphs = None
        self.neg_nodes = None
        self.org_sub_graphs = None
        self.org_nodes = None

        self.device = device

    """
    导入恶意查询样本
    """   
    def load_synthetic_data(self, graph_type):
        """
        恶意子图和对应恶意节点
        """
        self.neg_sub_graphs = dict(zip(np.array(self.unique_labels), [[] for _ in range(self.n_classes)]))
        self.neg_nodes = dict(zip(np.array(self.unique_labels), [[] for _ in range(self.n_classes)]))

        """
        加载恶意查询样本
        """
        query_save_path ='%s/%s/%s_%s_%s/%s/%s/%s_%s_%s_%s_%s/' % (self.query_save_path, self.dataset, int(self.train_size*10), int(self.test_size*10), int(self.val_size*10), self.model_type,\
            graph_type, self.target_model_type, self.target_gnn, self.target_num_layers, self.target_hidden_size, self.target_seed)
        entries = len(os.listdir(query_save_path))
        
        """
        从所有恶意样本中采样graph_count个图
        """
        graph_numbers = random.sample(range(entries), self.graph_count)
        # graph_numbers = random.sample(range(entries), 1)

        for idx in tqdm(graph_numbers):
            graph_name = query_save_path + f"{idx+1}.graph"
            graphs, _ = dgl.load_graphs(graph_name)
            graph = graphs[0].to(self.device)
            graph = graph.to(self.device)

            """
            目标模型推理graph
            """
            logits, _ = self.target_model(graph, graph.ndata['features'])
            logits = logits.detach()
            labels = th.argmax(logits, dim = 1)

            for node in graph.nodes():
                """
                遍历graph中的每一个节点,提取k阶子图
                """
                sub_graph, node_ids_in_subgraph = dgl.khop_in_subgraph(graph, node, k=self.k_neighbors)
                train_mask = th.zeros(sub_graph.num_nodes(), dtype=th.bool).to(self.device)
                train_mask[node_ids_in_subgraph] = True
                sub_graph.ndata['train_mask'] = train_mask
                sub_labels = th.tensor(labels[node]).expand(sub_graph.num_nodes()).to(self.device)
                sub_graph.ndata['labels'] = sub_labels

                self.neg_sub_graphs[labels[node].item()].append(sub_graph) 
                self.neg_nodes[labels[node].item()].append(node_ids_in_subgraph.item())

    """
    导入原样本
    """   
    def load_original_data(self):
        """
        原子图和对应原节点
        """
        self.org_sub_graphs = dict(zip(np.array(self.unique_labels), [[] for _ in range(self.n_classes)]))
        self.org_nodes = dict(zip(np.array(self.unique_labels), [[] for _ in range(self.n_classes)]))
        
        """
        目标模型推理原始图
        """
        logits, _ = self.target_model(self.g, self.g.ndata['features'])
        logits = logits.detach()
        labels = th.argmax(logits, dim = 1)


        for node in tqdm(self.g.nodes()):
            """
            遍历原始图中的每一个节点,提取k阶子图
            """
            sub_graph, node_ids_in_subgraph = dgl.khop_in_subgraph(self.g, node, k=self.k_neighbors)
            train_mask = th.zeros(sub_graph.num_nodes(), dtype=th.bool).to(self.device)
            train_mask[node_ids_in_subgraph.item()] = True
            sub_graph.ndata['train_mask'] = train_mask
            sub_labels = th.tensor(labels[node]).expand(sub_graph.num_nodes()).to(self.device)
            sub_graph.ndata['labels'] = sub_labels

            self.org_sub_graphs[labels[node].item()].append(sub_graph) 
            self.org_nodes[labels[node].item()].append(node_ids_in_subgraph.item())

    """
    创建数据集
    """
    def create_encoder_dataset(self, attack_type):
        """
        加载恶意图和原始图
        """
        self.load_synthetic_data(attack_type)
        self.load_original_data()

        self.neg_graphs = []
        self.org_graphs = []

        """
        确定每个类别子图队列的长度
        """
        sub_len = dict(zip(np.array(self.unique_labels), [0 for _ in range(self.n_classes)]))
        for label in self.unique_labels:
            sub_len[label.item()] = min(len(self.neg_sub_graphs[label.item()]), len(self.org_sub_graphs[label.item()]))
        
        """
        将对应子图加入数据集队列
        """
        for label, length in sub_len.items():
            for idx in range(length):
                self.neg_graphs.append(self.neg_sub_graphs[label][idx])
                self.org_graphs.append(self.org_sub_graphs[label][idx])
        
        """
        将子图组合为一个图
        """
        self.neg_graph = dgl.batch(self.neg_graphs)
        self.org_graph = dgl.batch(self.org_graphs)
        
        """
        创建数据增强掩码
        """
        feat_mask = get_seat_feat_mask(self.org_graph.ndata['features'], self.mask_rate).to(self.device)
        self.pos_graph = self.org_graph
        self.pos_graph.ndata['features'] = self.pos_graph.ndata['features'] * (1 - feat_mask)

        return self.org_graph, self.neg_graph, self.pos_graph


"""
Fdinet methods
get_fdinet_feat_mask
FdinetDataset类
"""

def get_fdinet_feat_mask(features, mask_rate):
    """
    创建数据增强掩码
    """
    feat_node = features.shape[1]
    mask = th.zeros(features.shape)
    samples = np.random.choice(feat_node, size=int(feat_node * mask_rate), replace=False)
    mask[:, samples] = 1
    return mask

def setup_seed(args):
    random.seed(args.defense_seed)
    np.random.seed(args.defense_seed)
    th.manual_seed(args.defense_seed)
    th.cuda.manual_seed(args.defense_seed)
    th.cuda.manual_seed_all(args.defense_seed)
    if not args.classification and args.encode_option == 2 and args.defense_model == 'gru': args.encode_option = 0
    elif not args.classification and args.encode_option == 0 and args.defense_model == 'gru':   args.encode_option = 2
    th.backends.cudnn.deterministic = True
    th.backends.cudnn.benchmark = False

class FdinetDataset(object):
    def __init__(self, args, target_model, g, device): 
        """
        数据集参数
        """
        self.g = g
        self.query_save_path = args.query_save_path
        self.dataset = args.dataset
        self.model_type = args.model_type
        self.target_model_type = args.target_model
        self.target_gnn = args.target_gnn
        self.target_num_layers = args.target_num_layers
        self.target_hidden_size = args.target_hidden_size
        self.target_seed = args.target_seed
        self.train_size = args.train_size
        self.test_size = args.test_size
        self.val_size = args.val_size
        self.graph_type = args.attack_type

        """
        目标模型参数
        """
        self.device = device
        self.target_model = target_model.to(self.device)
        self.n_classes = args.n_classes
        self.feature_size = args.feature_size
        self.unique_labels = args.unique_labels
        """
        Fdinet参数
        """
        self.fdinet_mask_rate = args.fdinet_mask_rate
        self.fdinet_top_k = args.fdinet_top_k
        self.fdinet_pos_sample_ratio = args.fdinet_pos_sample_ratio
        self.fdinet_neg_sample_ratio = args.fdinet_neg_sample_ratio
        self.fdinet_test_size = args.fdinet_test_size
        self.fdinet_graph_count = args.fdinet_graph_count

    def create_anchor_set(self):
        """
        创建锚点图集合
        """
        top_nodes_dict = {}
        selected_output = {}

        """
        获得分类结果以及中间输出
        """
        logits, embs, inter_outputs = self.target_model(self.g, self.g.ndata['features'], True)
        preds = th.softmax(logits.detach().cpu(), dim = 1)

        """
        从每个节点类别中选择top_k个置信度最高的节点
        """
        for class_id in range(self.n_classes):
            class_probs = preds[:, class_id]
            top_indices = th.topk(class_probs, min(self.fdinet_top_k, len(class_probs))).indices
            top_nodes_dict[class_id] = top_indices.tolist()
        
        for class_id, node_ids in top_nodes_dict.items():
            """
            拼接每个节点对应的中间输出
            """
            selected_output[class_id] = []
            for node_id in node_ids:
                inter_embs = []
                for layer_output in inter_outputs:
                    inter_embs.append(layer_output[node_id])
                selected_output[class_id].append(th.cat(inter_embs, dim = 0))

        self.anchor_set = selected_output

    def create_pos_set(self):
        """
        创建原始图集合
        """
        selected_nodes = {}
        selected_outputs = {}
        
        """
        进行数据增强
        """
        feat_mask = get_fdinet_feat_mask(self.g.ndata['features'], self.fdinet_mask_rate).to(self.device)
        pos_graph = self.g
        pos_graph.ndata['features'] = pos_graph.ndata['features'] * (1 - feat_mask)

        """
        目标模型推理
        """
        logits, embs, inter_outputs = self.target_model(pos_graph, pos_graph.ndata['features'], True)
        labels = th.argmax(logits, dim = 1)
        
        """
        从所有节点中随机采样若干节点
        """
        for class_id in range(self.n_classes):
            total_nodes = th.where(labels == class_id)[0]
            sample_size = int(total_nodes.shape[0] * self.fdinet_pos_sample_ratio)
        
            if sample_size > 0:
                selected_nodes[class_id] = total_nodes[th.randperm(total_nodes.shape[0])[:sample_size]].tolist()
            else:
                selected_nodes[class_id] = total_nodes[th.randperm(total_nodes.shape[0])[:1]].tolist()
                
        for class_id, node_ids in selected_nodes.items():
            """
            拼接每个节点对应的中间输出
            """
            selected_outputs[class_id] = []
            for node_id in node_ids:
                inter_embs = []
                for layer_output in inter_outputs:
                    inter_embs.append(layer_output[node_id])
                selected_outputs[class_id].append(th.cat(inter_embs, dim = 0))
    
        self.pos_set = selected_outputs

    def create_neg_set(self, graph_type):
        selected_outputs = dict(zip(np.array(self.unique_labels), [[] for _ in range(self.n_classes)]))
        
        """
        加载恶意查询样本
        """
        query_save_path ='%s/%s/%s_%s_%s/%s/%s/%s_%s_%s_%s_%s/' % (self.query_save_path, self.dataset, int(self.train_size*10), int(self.test_size*10), int(self.val_size*10), self.model_type,\
            graph_type, self.target_model_type, self.target_gnn, self.target_num_layers, self.target_hidden_size, self.target_seed)
        entries = len(os.listdir(query_save_path))

        """
        采样若干图
        """
        graph_numbers = random.sample(range(entries), self.fdinet_graph_count)

        """
        生成图编码
        """
        for idx in tqdm(graph_numbers):
            graph_name = query_save_path + f"/{idx+1}.graph"
            graphs, _ = dgl.load_graphs(graph_name)
            graph = graphs[0].to(self.device)

            graph = graph.to(self.device)
            logits, embs, inter_outputs = self.target_model(graph, graph.ndata['features'], True)
            
            labels = th.argmax(logits, dim = 1)
            selected_nodes = {}

            for class_id in range(self.n_classes):
                total_nodes = th.where(labels == class_id)[0]
                sample_size = int(total_nodes.shape[0] * self.fdinet_neg_sample_ratio)
        
                if sample_size > 0:
                    selected_nodes[class_id] = total_nodes[th.randperm(total_nodes.shape[0])[:sample_size]].tolist()
                else:
                    selected_nodes[class_id] = total_nodes[th.randperm(total_nodes.shape[0])[:1]].tolist()
                
            for class_id, node_ids in selected_nodes.items():
                """
                拼接每个节点对应的中间输出
                """
                for node_id in node_ids:
                    inter_embs = []
                    for layer_output in inter_outputs:
                        inter_embs.append(layer_output[node_id].detach())
                    concatenated_feature = th.cat(inter_embs, dim=0)
                    selected_outputs[class_id].append(concatenated_feature)

        self.neg_set = selected_outputs

    def compute_feature_distortion_index(self):
        """
        根据锚点计算特征
        """              
        pos_features_list = []
        neg_features_list = []

        # 计算正样本特征
        for label, pos_embs in self.pos_set.items():
            for pos_emb in pos_embs:
                graph_dist_vector = []
                for anchor in self.anchor_set[label]:
                    # 计算 L2 范数并转为标量 Tensor
                    dist = th.norm(pos_emb - anchor, p=2)
                    graph_dist_vector.append(dist)
                # 将该样本到所有锚点的距离转为 [num_anchors] 的 Tensor
                pos_features_list.append(th.stack(graph_dist_vector))

        # 计算负样本特征
        for label, neg_embs in self.neg_set.items():
            for neg_emb in neg_embs:
                graph_dist_vector = []
                for anchor in self.anchor_set[label]:
                    dist = th.norm(neg_emb - anchor, p=2)
                    graph_dist_vector.append(dist)
                neg_features_list.append(th.stack(graph_dist_vector))

        # 返回形状: (num_samples, num_anchors) 的 Tensor
        return th.stack(pos_features_list, dim=0), th.stack(neg_features_list, dim=0)
    
    def create_dataset(self, graph_type):
        """
        创建锚点图，原始图和恶意图
        """
        self.create_anchor_set()
        self.create_pos_set()
        self.create_neg_set(graph_type)
        
        """
        根据锚点计算特征
        """  
        pos_features, neg_features = self.compute_feature_distortion_index()
        
        """
        根据锚点计算特征
        """ 
        pos_features = pos_features.to(self.device)
        neg_features = neg_features.to(self.device)

        """
        生成标签
        """
        pos_labels = th.zeros(pos_features.shape[0], device=self.device)
        neg_labels = th.ones(neg_features.shape[0], device=self.device)

        """
        拼接全集
        """
        total_features = th.cat((pos_features, neg_features), dim=0)
        total_labels = th.cat((pos_labels, neg_labels), dim=0)

        input_size = total_features.shape[1]

        return self.anchor_set, total_features, total_labels

"""
my_fingerprinting
GraphEnv类
"""

class GraphEnv(object):
    def __init__(self, n_classes, feature_size, g, node_idx, target_model, neg_shadow_model, pos_shadow_model, device):
        """
        指纹缓存：
        n_classes:类别数量
        feature_size:节点特征维度
        g:待加入指纹的样本
        node_idx:g中的对应待加入指纹的节点
        target_model:目标模型
        neg_shadow_model:负影子模型
        pos_shadow_model:正影子模型
        """
        self.g = g
        self.n_classes = n_classes
        self.feature_size = feature_size
        self.device = device
        self.node_idx = node_idx
        self.target_model = target_model
        self.neg_shadow_model = neg_shadow_model
        self.pos_shadow_model = pos_shadow_model
        self.target_model = self.target_model.to(self.device)
        self.neg_shadow_model = self.neg_shadow_model.to(self.device)
        self.pos_shadow_model = self.pos_shadow_model.to(self.device)
        self.target_model.eval()
        self.neg_shadow_model.eval()
        self.pos_shadow_model.eval()
        """
        mu:均值
        sigma:标准差
        """
        self.mu = self.g.ndata['features'].mean(0).to(device)
        self.sigma = self.g.ndata['features'].std(0).to(device)

    def get_loss(self, current_g, node_index):
        """
        计算损失
        """
        with th.no_grad():
            t_logit, _ = self.target_model(current_g, current_g.ndata['features'])
            ns_logit, _ = self.neg_shadow_model(current_g, current_g.ndata['features'])
            ps_logit, _ = self.pos_shadow_model(current_g, current_g.ndata['features'])       
        
        t_logit = t_logit[node_index].reshape(1, -1)
        t_label = th.argmax(t_logit, dim=1)
        ns_logit = ns_logit[node_index].reshape(1, -1)
        ns_label = th.argmax(ns_logit, dim=1)
        ps_logit = ps_logit[node_index].reshape(1, -1)
        ps_label = th.argmax(ps_logit, dim=1)
        
        """
        损失：拉近negative_model与target_model，拉远positive_model与target_model
        成功标志：通过加入此节点，是否发生改变
        """
        return F.cross_entropy(ps_logit, t_label).item() - F.cross_entropy(ns_logit, t_label).item(), \
            (t_label != ps_label) and (t_label == ns_label), t_label

    def get_reward(self, node_index, previous_g, current_g):
        """
        计算reward，插入节点前后值损失差值，如果成功反转标签则加10奖励
        """
        with th.no_grad():
            current_loss, success, t_label = self.get_loss(current_g, node_index)
            previous_loss = self.get_loss(previous_g, node_index)[0]
            if success:
                return current_loss - previous_loss + 10, success, t_label
            else:
                return current_loss - previous_loss, success, t_label

class GraphEnvv2(object):
    def __init__(self, n_classes, feature_size, g, node_idx, target_model, neg_shadow_models, pos_shadow_model, threshold, device):
        """
        指纹缓存：
        n_classes:类别数量
        feature_size:节点特征维度
        g:待加入指纹的样本
        node_idx:g中的对应待加入指纹的节点
        target_model:目标模型
        neg_shadow_models:负影子模型集合
        pos_shadow_model:正影子模型
        """
        self.g = g
        self.n_classes = n_classes
        self.feature_size = feature_size
        self.device = device
        self.node_idx = node_idx
        self.threshold = threshold
        self.target_model = target_model
        self.neg_shadow_models = neg_shadow_models
        self.pos_shadow_model = pos_shadow_model

        self.target_model = self.target_model.to(self.device)
        self.pos_shadow_model = self.pos_shadow_model.to(self.device)
        self.target_model.eval()
        self.pos_shadow_model.eval()

        """
        mu:均值
        sigma:标准差
        """
        self.mu = self.g.ndata['features'].mean(0).to(device)
        self.sigma = self.g.ndata['features'].std(0).to(device)

    def get_loss(self, current_g, node_index):
        """
        计算损失
        """
        negative_losses = []
        success_count = 0

        with th.no_grad():
            t_logit, _ = self.target_model(current_g, current_g.ndata['features'])
            ps_logit, _ = self.pos_shadow_model(current_g, current_g.ndata['features'])

            t_logit = t_logit[node_index].reshape(1, -1)
            t_label = th.argmax(t_logit, dim=1)
            ps_logit = ps_logit[node_index].reshape(1, -1)
            ps_label = th.argmax(ps_logit, dim=1)

            for negative_model in self.neg_shadow_models:
                ns_logit, _ = negative_model(current_g, current_g.ndata['features'])       
                ns_logit = ns_logit[node_index].reshape(1, -1)
                ns_label = th.argmax(ns_logit, dim=1)
                negative_losses.append(F.cross_entropy(ns_logit, t_label).item())
                if t_label == ns_label:
                    success_count += 1
        # print(success_count)
        """
        损失：拉近negative_model与target_model，拉远positive_model与target_model
        成功标志：通过加入此节点，是否发生改变
        """
        return F.cross_entropy(ps_logit, t_label).item() - sum(negative_losses) / len(negative_losses), \
            (t_label != ps_label) and (success_count / len(self.neg_shadow_models)) > self.threshold, t_label

    def get_reward(self, node_index, previous_g, current_g):
        """
        计算reward，插入节点前后值损失差值，如果成功反转标签则加10奖励
        """
        with th.no_grad():
            current_loss, success, t_label = self.get_loss(current_g, node_index)
            previous_loss = self.get_loss(previous_g, node_index)[0]
            if success:
                return current_loss - previous_loss + 10, success, t_label
            else:
                return current_loss - previous_loss, success, t_label
            
def inject_node(g, feat):
    """
    在dgl图中插入节点
    """
    nid = g.num_nodes()
    g = dgl.add_nodes(g, 1, {'features': feat.reshape(1, -1)})
    g = dgl.add_edges(g, nid, nid) # add self loop
    # print(g)
    return g

def wire_edge(g, dst):
    """
    在节点之间插入边
    """
    g = dgl.add_edges(g, th.tensor([dst, g.number_of_nodes() - 1]).to(g.device),\
         th.tensor([g.number_of_nodes() - 1, dst]).to(g.device))
    return g

"""
Grove方法
feature_engineering
"""

"""
获取特征
"""
def feature_engineering(target, suspect):
    return (target-suspect)**2