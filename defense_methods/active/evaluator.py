import torch as th
import numpy as np
from defense_methods.active.my_detection import MyDetectionDetector
from defense_methods.active.seat import SeatDetector
from defense_methods.active.fdinet import FdinetDetector
from defense_methods.active.prada import PradaDetector
from attack_models.generator import FeatureGenerator
from utils.attack_util import generate_graph
import dgl
import gc
from cli_parser import get_attack_args
from attack_methods.attack_simulator import MyAttackSimulator
import logging
from utils.defense_util import setup_seed
from defense_models.target_model import TargetModel
from tqdm import *
import time

"""
主动防御评估器
"""
class DetectionEvaluator(object):
    def __init__(self, args, g, test_g, test_idx, device):
        self.g = g

        self.device = device
        self.feature_size = args.feature_size
        self.n_classes = args.n_classes
        self.transductive = args.transductive
        self.target_model_type = args.target_model
        self.target_gnn = args.target_gnn
        self.target_num_layers = args.target_num_layers
        self.target_hidden_size = args.target_hidden_size
        self.target_seed = args.target_seed
        self.train_size = args.train_size
        self.test_size = args.test_size
        self.val_size = args.val_size
        self.begin_idx = args.max_sequence_length - 1
        self.model_type = args.model_type
        self.test_g = test_g.to(self.device)
        self.test_idx = test_idx
        setup_seed(args)
        """
        载入目标模型
        """
        target_path = '%s/%s/%s_%s_%s/%s/%s_%s_%s_%s_%s/' % (args.target_path, args.dataset,int(args.train_size*10), int(args.test_size*10), int(args.val_size*10), args.model_type, args.target_model,\
                     args.target_gnn, args.target_num_layers, args.target_hidden_size, args.target_seed)
        target_name = "target_model"
        self.target_model = th.load('{}/{}'.format(target_path, target_name), map_location=th.device('cpu'))

        self.target_model = self.target_model.to(device)
        self.target_model.eval()

        """
        是否保存测试图数据
        """
        self.save_path = target_path

        # self.inference_time = []
        self.detectors = {
            "my_detection":{'detector':None, 'TP':0, 'TN':0, 'FP':0, 'FN':0, 'inference_time':[], 'detection_time':[]},
            # "seat":{'detector':None,'TP':0, 'TN':0, 'FP':0, 'FN':0, 'inference_time':[], 'detection_time':[]},
            # "fdinet":{'detector':None,'TP':0, 'TN':0, 'FP':0, 'FN':0, 'inference_time':[], 'detection_time':[]},
            # "prada":{'detector':None,'TP':0, 'TN':0, 'FP':0, 'FN':0, 'inference_time':[], 'detection_time':[]}
        }

    def data_preparation(self, args):
        self.noise_generator = FeatureGenerator(args.eval_nz, args.eval_generator_dropout, self.feature_size)
        self.noise_generator = self.noise_generator.to(self.device)
        self.noise_generator.eval()
        self.normal_data_generation(args)
        attack_types = ['my_attack', 'my_attack_slaps', 'my_attack_competitive']
        self.attack_data_generation(args, attack_types)

    def normal_data_generation(self, args):
        random_graph_seq = []
        random_evaluation_size = args.random_evaluation_size
        original_graph_seq = []
        original_evaluation_size = args.original_evaluation_size
        counter = 1
        """
        生成随机图
        """
        for _ in range(random_evaluation_size):
            z = th.randn((args.eval_batch_size, args.eval_nz)).to(self.device)

            fake = self.noise_generator(z).detach()
            fake_graph = generate_graph(fake, args.eval_connection, args.eval_k, args.eval_knn_metrics, args.eval_thresholds, self.device)
            random_graph_seq.append(fake_graph)

        dgl.save_graphs(self.save_path + 'random.graph', random_graph_seq)
        # print(random_graph_seq)
        del random_graph_seq
        gc.collect()

        # """
        # 生成原始图
        # """
        # for _ in range(original_evaluation_size):
        #     num_nodes_to_sample = 128
        #     # 随机选择节点索引
        #     selected_indices = th.randperm(self.g.num_nodes())[:num_nodes_to_sample].to(self.device)
        #     # 创建子图
        #     qeury_g = self.g.subgraph(selected_indices)
        #     query_g = qeury_g.to(self.device)
        #     original_graph_seq.append(query_g)

        # dgl.save_graphs(self.save_path + 'original.graph', original_graph_seq)
        # # print(original_graph_seq)
        # del original_graph_seq
        # gc.collect()

    def attack_data_generation(self, args, attack_types):
        attack_args = get_attack_args(defense_use = True)

        if isinstance(attack_args, tuple):
            attack_args = attack_args[0]
        attack_args.ln = True
        attack_args.bn = True
        attack_args.res = True


        attack_evaluation_size = args.attack_evaluation_size

        for i, attack_type in enumerate(attack_types):
            simulator = MyAttackSimulator(args, attack_type, self.target_model, self.save_path, self.device)
            simulator.init_attack_configurations(attack_args)
            graph_seq = simulator.attack(attack_evaluation_size)

    def init(self, args):
        self.detectors["my_detection"]['detector'] = MyDetectionDetector(args, self.device)
        # self.detectors["seat"]['detector'] = SeatDetector(args, self.device)
        # self.detectors["fdinet"]['detector'] = FdinetDetector(args, self.device)
        # self.detectors["prada"]['detector'] = PradaDetector(args)

        self.detectors["my_detection"]['detection_time'].clear()
        # self.detectors["seat"]['detection_time'].clear()
        # self.detectors["fdinet"]['detection_time'].clear()
        # self.detectors["prada"]['detection_time'].clear()

        self.detectors["my_detection"]['inference_time'].clear()
        # self.detectors["seat"]['inference_time'].clear()
        # self.detectors["fdinet"]['inference_time'].clear()
        # self.detectors["prada"]['inference_time'].clear()


        """
        prada需要用目标模型数据集对检查器初始化
        """
        if args.transductive:
            preds, embs = self.target_model(self.g, self.g.ndata['features'])
            for name, detector in self.detectors.items():
                if name == 'my_detection':
                    detector['detector'].detect(self.g, preds, embs)
                elif name == 'prada':
                    probs = th.softmax(preds, dim = 1)
                    detector['detector'].detect(self.g, probs)
                else:
                    is_attack = detector['detector'].detect(self.g)
        else:
            preds, embs = self.target_model(self.test_g, self.test_g.ndata['features'])
            for name, detector in self.detectors.items():
                if name == 'my_detection':
                    detector['detector'].detect(self.test_g, preds, embs)
                elif name == 'prada':
                    probs = th.softmax(preds, dim = 1)
                    detector['detector'].detect(self.test_g, probs)
                else:
                    is_attack = detector['detector'].detect(self.test_g)

    def evaluate(self, args):

        eval_seqs = [['original.graph', 0],
            ['random.graph', 0],
            ['my_attack.graph', 1],
            ['my_attack_competitive.graph', 1],
            ['my_attack_slaps.graph', 1]]
        
        # eval_seqs = [['random.graph', 0]]

        for seq in eval_seqs:
            graph_seq = dgl.load_graphs(self.save_path + seq[0])
            self.init(args)
            for name, detector in self.detectors.items():
                true_value, false_value, inference_time, detection_time = self.evaluate_detector(detector['detector'],name, graph_seq[0])

                if seq[1] == 0:
                    detector['TN'] += false_value
                    detector['FP'] += true_value
                else:
                    detector['FN'] += false_value
                    detector['TP'] += true_value

                detector['inference_time'].extend(inference_time)
                detector['detection_time'].extend(detection_time)

        for name, detector in self.detectors.items():
            TP = detector['TP']
            TN = detector['TN']
            FP = detector['FP']
            FN = detector['FN']

            accuracy = (TP + TN) / (TP + TN + FP + FN) if (TP + TN + FP + FN) > 0 else 0
            precision = TP / (TP + FP) if (TP + FP) > 0 else 0
            recall = TP / (TP + FN) if (TP + FN) > 0 else 0
            f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
            avg_inference = np.mean(detector['inference_time'])
            avg_detection = np.mean(detector['detection_time'])
            logging.info("Detection Method: {} | Accuracy {:.4f} | Precision {:.4f} | Recall {:.4f} | F1 {:.4f} | Inference Time: {:.4f} ms | Detection Time: {:.4f} ms | Total Time: {:.4f} ms".format(name, accuracy, recall, precision, f1, avg_inference, avg_detection, avg_inference+avg_detection))

    def evaluate_detector(self, detector, detector_type, graph_seq):

        true_value = 0
        false_value = 0
        detection_time = []
        inference_time = []

        for idx in tqdm(range(len(graph_seq))):
            graph = graph_seq[idx]
            with th.no_grad():
                graph = graph.to(self.device)
                
                inference_start = time.time()
                logits, embs = self.target_model(graph, graph.ndata['features'])
                inference_end = time.time()
                inference_duration = (inference_end - inference_start) * 1000
                inference_time.append(inference_duration)

                detection_start = time.time()
                if detector_type == 'my_detection':
                    is_attack = detector.detect(graph, logits, embs)
                elif detector_type == 'prada':
                    probs = th.softmax(logits, dim = 1)
                    is_attack = detector.detect(graph, probs)
                else:
                    is_attack = detector.detect(graph)
                detection_end = time.time()
                detection_duration = (detection_end - detection_start) * 1000
                detection_time.append(detection_duration)
            
            if idx > self.begin_idx - 1:
                if is_attack:
                    true_value += 1
                else:
                    false_value += 1
        
        return true_value, false_value, inference_time, detection_time
            