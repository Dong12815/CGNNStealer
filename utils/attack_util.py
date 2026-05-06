import torch as th
import torch.nn.functional as F
import dgl
import numpy as np
import networkx as nx
from sklearn.neighbors import kneighbors_graph
import logging
import random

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
SLAPS函数：
nearest_neighbors
get_random_mask
get_loss
slaps_structure_generation
"""

def nearest_neighbors(X, k, metric):
    """
    获取图的KNN结构
    """
    adj = kneighbors_graph(X, k, metric=metric)
    adj = np.array(adj.todense(), dtype=np.float32)
    adj += np.eye(adj.shape[0])
    return adj

def get_random_mask(features, pos_mask_ratio, neg_mask_ratio, is_ogb, device):
    """
    对节点特征进行随机掩码
    """
    if is_ogb:
        probs = th.full(features.shape, 1 / pos_mask_ratio).to(device)
        mask = th.bernoulli(probs)
    else:
        nones = th.sum(features > 0.0).float()
        nzeros = features.shape[0] * features.shape[1] - nones
        pzeros = nones / nzeros / pos_mask_ratio * neg_mask_ratio
        probs = th.zeros(features.shape).to(device)
        probs[features == 0.0] = pzeros
        probs[features > 0.0] = 1 / pos_mask_ratio
        mask = th.bernoulli(probs)
    return mask

def get_slaps_loss(structure_learner, features, mask, is_ogb, device):
    """
    计算去噪损失
    """
    if is_ogb:
        masked_features = features * (1 - mask)
        logits, Adj = structure_learner(features, masked_features)
        indices = mask > 0
        features_sign = th.sign(features).to(device) * 0.5 + 0.5
        loss = F.binary_cross_entropy_with_logits(logits[indices], features_sign[indices], reduction='mean')
    else:
        masked_features = features * (1 - mask)
        logits, Adj = structure_learner(features, masked_features)
        indices = mask > 0
        loss = F.binary_cross_entropy_with_logits(logits[indices], features[indices], reduction='mean')
    return loss, Adj

def slaps_structure_generation(args, fake_features, structure_learner, structure_optimizer, epoch, device):
    """
    解析参数
    """
    pos_mask_ratio, neg_mask_ratio, k, is_ogb, epochs, log_detail = args
    structure_learner.train()
    """
    训练结构生成器epochs轮
    """
    for j in range(1, epochs+1):
        structure_learner.train()
        structure_optimizer.zero_grad()
        mask = get_random_mask(fake_features, pos_mask_ratio, neg_mask_ratio, is_ogb, device)
        loss, learned_adj = get_slaps_loss(structure_learner, fake_features, mask, is_ogb, device)
        loss.backward()
        structure_optimizer.step()
        if log_detail:
            msg = "Epoch: {} | Structure generation iteration: {} | loss: {:.4f}".format(epoch, j, loss)
            logging.info(msg)
    
    """
    获取top-k邻接矩阵
    """
    diag_mask = th.eye(learned_adj.size(0), dtype=th.bool, device=learned_adj.device)
    masked_adj = learned_adj.masked_fill(diag_mask, -float('inf')) 
    
    _, topk_indices = masked_adj.topk(k=k, dim=1)            
    binary_adj = th.zeros_like(learned_adj)
    binary_adj[diag_mask] = 1                                  
    binary_adj.scatter_(dim=1, index=topk_indices, value=1)    
    edges = binary_adj.nonzero().t()
    
    """
    生成fake_graph
    """
    fake_graph = dgl.graph((edges[0], edges[1]))
    fake_graph.ndata['features'] = fake_features
    return fake_graph

def adj_to_graph(adj, k, features):
    """
    将邻接矩阵和图节点特征结合在一起形成dgl graph
    """
    diag_mask = th.eye(adj.size(0), dtype=th.bool, device=adj.device)
    masked_adj = adj.masked_fill(diag_mask, -float('inf')) 
    
    _, topk_indices = masked_adj.topk(k=k, dim=1)            
    binary_adj = th.zeros_like(adj)
    binary_adj[diag_mask] = 1                                  
    binary_adj.scatter_(dim=1, index=topk_indices, value=1)    
    edges = binary_adj.nonzero().t()

    fake_graph = dgl.graph((edges[0], edges[1]))
    fake_graph.ndata['features'] = features
    return fake_graph

def setup_seed(args):
    random.seed(args.attack_seed)
    np.random.seed(args.attack_seed)
    th.manual_seed(args.attack_seed)
    th.cuda.manual_seed(args.attack_seed)
    th.cuda.manual_seed_all(args.attack_seed)
    if args.experiment_type != 'my_attack': args.replay_every = 10
    th.backends.cudnn.deterministic = True
    th.backends.cudnn.benchmark = False



"""
contrastive函数:
contrastive_loss
contrastive_structure_generation
node_selection
node_sampling
"""
def contrastive_loss(x, x_aug, temperature=0.2, sym=True):
    """
    计算对比学习损失
    """
    batch_size, _ = x.size()
    x_abs = x.norm(dim=1)
    x_aug_abs = x_aug.norm(dim=1)

    sim_matrix = th.einsum('ik,jk->ij', x, x_aug) / th.einsum('i,j->ij', x_abs, x_aug_abs)
    sim_matrix = th.exp(sim_matrix / temperature)
    pos_sim = sim_matrix[range(batch_size), range(batch_size)]
    if sym:
        loss_0 = pos_sim / (sim_matrix.sum(dim=0) - pos_sim)
        loss_1 = pos_sim / (sim_matrix.sum(dim=1) - pos_sim)

        loss_0 = - th.log(loss_0).mean()
        loss_1 = - th.log(loss_1).mean()
        loss = (loss_0 + loss_1) / 2.0
        return loss
    else:
        loss_1 = pos_sim / (sim_matrix.sum(dim=1) - pos_sim)
        loss_1 = - th.log(loss_1).mean()
        return loss_1

def contrastive_structure_generation(args, fake_feature, structure_generator, encoder, structure_generator_optimizer, encoder_optimizer, device):
    k, epoch, knn_metrics, iters, mask_rate, anchor_update, anchor_update_steps, log_detail = args
    
    """
    生成锚点图
    """
    anchor_adj = kneighbors_graph(fake_feature.cpu().numpy(), k, metric=knn_metrics)
    anchor_adj = np.array(anchor_adj.todense(), dtype=np.float32)
    anchor_adj += np.eye(anchor_adj.shape[0])
    anchor_adj = th.from_numpy(anchor_adj).to(device)
    
    """
    训练结构生成器
    """
    for j in range(1, iters+1):
        structure_loss = 0
        structure_generator_optimizer.zero_grad()
        encoder_optimizer.zero_grad()

        """
        利用结构学习器生成新结构
        """
        learned_adj = structure_generator(fake_feature)

        feat_size = fake_feature.shape[1]
        anchor_mask = th.zeros(fake_feature.shape).to(device)

        """
        数据增强
        """
        anchor_samples = np.random.choice(feat_size, size=int(feat_size * mask_rate), replace=False)
        anchor_mask[:, anchor_samples] = 1
        anchor_features = fake_feature * (1 - anchor_mask)
        learned_mask = th.zeros(fake_feature.shape).to(device)
        learned_samples = np.random.choice(feat_size, size=int(feat_size * mask_rate), replace=False)
        learned_mask[:, learned_samples] = 1
        learned_features = fake_feature * (1 - learned_mask)

        """
        利用encoder对数据增强结果进行编码
        """
        anchor_embs, _ = encoder(anchor_features, anchor_adj)
        learned_embs, _ = encoder(learned_features, learned_adj)

        """
        计算对比损失，反向传播
        """
        con_loss = contrastive_loss(anchor_embs, learned_embs)
        con_loss.backward()
        structure_generator_optimizer.step()
        structure_loss += con_loss

        """
        更新锚点图
        """
        if (1 - anchor_update) and (anchor_update == 0 or j % anchor_update_steps == 0):
            anchor_adj = anchor_adj * anchor_update + learned_adj.detach().cpu() * (1 - anchor_update)
        
        """
        记录日志
        """
        if log_detail:
            msg = "Epoch: {} | Structure generation iteration: {} | loss: {:.4f}".format(epoch, j, con_loss)
            logging.info(msg)
    
    """
    将生成结构与节点特征组合为dgl图
    """
    diag_mask = th.eye(learned_adj.size(0), dtype=th.bool, device=learned_adj.device)
    masked_adj = learned_adj.masked_fill(diag_mask, -float('inf')) 
    
    _, topk_indices = masked_adj.topk(k=k, dim=1)            
    binary_adj = th.zeros_like(learned_adj)
    binary_adj[diag_mask] = 1                                  
    binary_adj.scatter_(dim=1, index=topk_indices, value=1)    
    edges = binary_adj.nonzero().t()

    fake_graph = dgl.graph((edges[0], edges[1]))
    fake_graph.ndata['features'] = fake_feature
    return fake_graph

def node_selection(replay_memory, n_classes, unique_labels, labels, embs, alpha, batch_size):
    """
    在查询结果中筛选子图准备更新子图缓存
    """
    centers = {}
    
    """
    计算预测熵
    """
    probs = th.softmax(embs, dim = -1)
    clamped_probs = th.clamp(probs, min=1e-10)
    entropy = -th.sum(clamped_probs * th.log(clamped_probs), dim=-1)
    
    """
    node_distribution：子图中心节点在子图中的位置
    node_score：子图中心节点对应的筛选分数
    selected：已选择的子图节点
    """
    node_distribution = dict(zip(np.array(th.unique(unique_labels)), [[] for _ in range(n_classes)]))
    node_score = dict(zip(np.array(th.unique(unique_labels)), [[] for _ in range(n_classes)]))
    selected = dict(zip(np.array(th.unique(unique_labels)), [[] for _ in range(n_classes)]))
    
    """
    获得每个子图队列的中心子图
    """
    for label in unique_labels:
        centers[label.item()] = replay_memory.label_center(label.item())
    
    for i in range(len(embs)):
        node_distribution[labels[i].item()].append(i)
        
        """
        计算距离得分
        """
        if centers[labels[i].item()] is None:
            dis_score = 0
        else:
            dis_score = 1 / 1 + th.norm(embs[i] - centers[labels[i].item()], p=2)
        
        """
        计算熵得分
        """
        entropy_score = entropy[i]

        """
        计算总得分
        """
        node_score[labels[i].item()].append(alpha * entropy_score + (1 - alpha) * dis_score)
       
    for label in unique_labels:
        if replay_memory.get_length_by_label(label) < replay_memory.min_length:
            """
            如果replay_memory中某标签对应队列长度小于最小长度，则全部筛选
            """
            selected[label.item()] = node_distribution[label.item()]
        else:
            """
            如果replay_memory中某标签对应队列长度大于最小长度，则根据得分筛选
            """
            sorted_indexs = [i for i, v in sorted(enumerate(node_score[label.item()]), key=lambda x: -x[1])]
            update_size = batch_size // 16 if len(sorted_indexs) >= batch_size // 16 else len(sorted_indexs)
            selected[label.item()] = [node_distribution[label.item()][sorted_indexs[idx]] for idx in range(update_size)]
    return selected

def node_sampling(replay_memory, n_classes, unique_labels,labels, batch_size):
    """
    对更新缓存的节点进行随机筛选
    """
    
    """
    node_distribution：子图中心节点在子图中的位置
    selected：已选择的子图节点
    """
    node_distribution = dict(zip(np.array(th.unique(unique_labels)), [[] for _ in range(n_classes)]))
    selected = dict(zip(np.array(th.unique(unique_labels)), [[] for _ in range(n_classes)]))
    
    for i in range(len(labels)):
        node_distribution[labels[i].item()].append(i)
       
    for label in unique_labels:
        if replay_memory.get_length_by_label(label) < replay_memory.min_length:
            """
            如果replay_memory中某标签对应队列长度小于最小长度，则全部筛选
            """
            selected[label.item()] = node_distribution[label.item()]
        else:
            """
            如果replay_memory中某标签对应队列长度大于最小长度，则根据得分筛选
            """
            update_size = batch_size // 16 if len(node_distribution[label.item()]) > batch_size // 16 else len(node_distribution[label.item()])
            selected[label.item()] = [node_distribution[label.item()][idx] for idx in range(update_size)]
    return selected

"""
通用函数
apply_non_linearity
top_k
training_epoch_calculation
normalize
top_similarity
"""
def apply_non_linearity(tensor, non_linearity, i):
    """
    非线性激活函数
    """
    if non_linearity == 'elu':
        return F.elu(tensor * i - i) + 1
    elif non_linearity == 'relu':
        return F.relu(tensor)
    elif non_linearity == 'none':
        return tensor
    else:
        raise NameError('We dont support the non-linearity yet')

def top_k(raw_graph, K):
    """
    获取raw_graph的top-k
    """
    values, indices = raw_graph.topk(k=int(K), dim=-1)
    assert th.max(indices) < raw_graph.shape[1]
    mask = th.zeros(raw_graph.shape).cuda()
    mask[th.arange(raw_graph.shape[0]).view(-1, 1), indices] = 1.

    mask.requires_grad = False
    sparse_graph = raw_graph * mask
    return sparse_graph

"""
根据查询量计算攻击轮数
"""
def training_epoch_calculation(args):
    args.total_query_budget = args.query_budget
    args.current_query_count = 0
    if args.experiment_type == 'attack_zero':
        args.cost_per_iteration = 0
        args.num_epochs = 100
    elif args.experiment_type == 'attack_one' or args.experiment_type == 'attack_one_slaps':
        args.cost_per_iteration = args.g_step * (1 + args.num_directions) + 1
        args.num_epochs = args.total_query_budget // args.cost_per_iteration + 1
    elif args.experiment_type == 'attack_two' or args.experiment_type == 'attack_two_slaps':
        args.cost_per_iteration = args.g_step + 1
        args.num_epochs = args.total_query_budget // args.cost_per_iteration + 1
    elif args.experiment_type == 'normal_query':
        args.num_epochs = args.total_query_budget
    else:
        args.cost_per_iteration = 1
        args.num_epochs = args.total_query_budget // args.cost_per_iteration + 1

"""
规范化矩阵
"""
def normalize(adj, mode):
    EOS = 1e-10
    if mode == "sym":
        inv_sqrt_degree = 1. / (th.sqrt(adj.sum(dim=1, keepdim=False)) + EOS)
        return inv_sqrt_degree[:, None] * adj * inv_sqrt_degree[None, :]
    elif mode == "row":
        inv_degree = 1. / (adj.sum(dim=1, keepdim=False) + EOS)
        return inv_degree[:, None] * adj
    else:
        exit("wrong norm mode")

"""
选择相似度大于阈值的节点对进行连接
"""
def top_similarity(raw_graph, threshold):
    mask = raw_graph > threshold
    mask.fill_diagonal_(True)
    
    # 应用掩码（保留梯度）
    sparse_graph = raw_graph * mask.float()
    
    return sparse_graph
    # return sparse_graph
