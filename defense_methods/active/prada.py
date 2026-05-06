from utils.defense_util import l2_dist, mean_dif_std, reject_outliers
from scipy import stats
import random
import numpy as np
import torch as th

class PradaDetector:
    def __init__(self, args):
        """
        该代理维护一个按目标类别分组的“增长集”（growing_set），
        通过计算查询图与该集合中已有图的距离来判断是否遇到异常输入。
        其核心假设是：正常输入与增长集的距离分布应接近正态分布，
        而对抗性攻击会导致距离分布异常。
        """
        self.prada_initialization(args)

    def prada_initialization(self, args):
        self.shapiro_threshold = args.shapiro_threshold
        """
        prada_sample_ratio:从图中的采样比例
        detect_frequency:检测频率
        """
        self.prada_sample_ratio = args.prada_sample_ratio
        self.detect_frequency = args.detect_frequency
        self.unique_labels = args.unique_labels
        self.n_classes = args.n_classes
        
        self.std_m = args.std_m
        self.prada_threshold_length = args.prada_threshold_length
        self.prada_sub_length = args.prada_sub_length
        """
        gs_size: 增长集大小
        growing_set:增长集
        threshold:growing_set更新阈值
        growing_set_dists:距离队列
        """
        self.gs_size = 0
        self.growing_set = dict(zip(np.array(self.unique_labels), [[] for _ in range(self.n_classes)]))
        self.input_distance = dict(zip(np.array(self.unique_labels), [[] for _ in range(self.n_classes)]))
        
       
        self.threshold = dict(zip(np.array(self.unique_labels), [0.0] * self.n_classes))
        self.growing_set_dists = dict(zip(np.array(self.unique_labels), [[] for _ in range(self.n_classes)]))
        
        self.queries_processed = 0

    def detect(self, graph, probs):
        """
        核心检测流程：
        （1）新类别处理：遇到新目标类别时直接添加到增长集
        （2）距离计算：计算查询图与增长集中所有图的最小距离
        （3）动态更新：当距离超过当前阈值时扩展增长集并更新阈值
        （4）攻击检测：定期使用夏皮罗-威尔克检验分析距离分布的正态性
        (仅考虑节点特征)
        """

        """
        随机从图中筛选若干节点特征加入growing set
        """
        attack_present = 0  

        labels = th.argmax(probs.detach().cpu(), dim=1)
        selected = random.sample(graph.nodes().tolist(), int(graph.num_nodes() * self.prada_sample_ratio))

        for node_id in selected:
            k = labels[node_id].item() 

            node_feature = graph.ndata['features'][node_id].cpu().numpy()
            # print(node_feature)
            
            if len(self.growing_set[k]) == 0:
                """
                如果该标签对应growing_set无节点特征，则直接加入，gs_size加一
                """
                self.growing_set[k].append(node_feature)
                self.gs_size += 1
            else:
                """
                否则计算新输入与growing_set中节点特征之间的l2距离，获得其中的最小值
                """
                dists_ = np.asarray([l2_dist(x, node_feature) for x in self.growing_set[k]])
                min_ = np.min(dists_)
                # print(min_)
                """
                将最小距离加入输入距离队列
                """

                self.input_distance[k].append(min_)

                """
                当最小值大于threshold时，将新的输入加入增长集
                """

                if min_ > self.threshold[k]:
                    self.growing_set[k].append(node_feature)
                    self.gs_size += 1
                    """
                    将当前最小距离加入距离队列
                    """
                    self.growing_set_dists[k].append(min_)
                    
                    """
                    更新threshold
                    """
                    threshold_candidate = mean_dif_std(np.asarray(self.growing_set_dists[k]))
                    self.threshold[k] = max(threshold_candidate, self.threshold[k])
        
        self.queries_processed += 1
        # print(self.threshold)
        """
        每间隔detect_frequency个query检测一次
        """
        if self.queries_processed % self.detect_frequency == 0:
            dists = []
            for _, dist in self.input_distance.items():
                if len(dist) >= self.prada_sub_length:
                    dists.extend(dist)
            
            """
            查找分布外的节点特征
            """
            dists = reject_outliers(np.asarray(dists), self.std_m)
            
            if len(dists) > self.prada_threshold_length:
                """
                当分布外节点超过阈值后，使用夏皮罗-威尔克检验分析距离分布的正态性
                """
                k2_2, p2 = stats.shapiro(dists)
                attack_present = 1 if k2_2 < self.shapiro_threshold else 0

        return attack_present