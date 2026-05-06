import os
os.environ["OMP_NUM_THREADS"] = '2'

import argparse
import pickle
import warnings
import logging
from utils.util import setup_seed
from utils.dataset import GraphGallery
from datetime import datetime
from cli_parser import get_passive_defense_args
import torch as th
import itertools
import gc
from defense_methods.passive.my_fingerprinting import MyFingerprinting, MyFingerprintingEvaluator, MyFingerprintingv2, MyFingerprintingEvaluatorv2
from defense_methods.passive.watermark import BackdoorWatermark, WatermarkEvaluator
from defense_methods.passive.grove import GROVE, GroveEvaluator
from defense_methods.passive.my_fingerprinting_baseline import MyFingerprintingBaseline, MyFingerprintingBaselineEvaluator
import numpy as np
from scipy import stats

"""
忽略来自 torch.nn._reduction 的警告 
"""
warnings.filterwarnings('ignore')

warnings.filterwarnings(
    "ignore", 
    module="torch.nn._reduction"
)

"""
禁用 PyTorch 警告
"""
th.set_warn_always(False)

class EvaluationModelLoader(object):
    """
    验证水印或指纹的效果
    """
    def __init__(self, args, g, node_idx, device):
        self.defense_method = args.defense_method 

        self.target_model_type = args.target_model
        self.target_gnn = args.target_gnn
        self.target_num_layers = args.target_num_layers
        self.target_hidden_size = args.target_hidden_size
        self.target_seed = args.target_seed
        self.model_type = args.model_type
        
        self.dataset = args.dataset
        self.train_size = args.train_size
        self.test_size = args.test_size
        self.val_size = args.val_size
        self.positive_path = args.positive_path
        self.negative_path = args.negative_path
        self.pos_acc = []
        self.pos_count = []
        self.neg_acc = []
        self.neg_count = []

        self.defense_method = args.defense_method
        self.device = device

        if self.defense_method == 'my_fingerprinting':
            self.evaluator = MyFingerprintingEvaluator(args, g, node_idx, self.device)
        if self.defense_method == 'my_fingerprinting_v2':
            self.evaluator = MyFingerprintingEvaluatorv2(args, g, node_idx, self.device)
        elif self.defense_method == 'my_fingerprinting_baseline':
            self.evaluator = MyFingerprintingBaselineEvaluator(args, self.device)
        elif self.defense_method == 'watermark':
            self.evaluator = WatermarkEvaluator(args, self.device)
        elif self.defense_method == 'grove':
            self.evaluator = GroveEvaluator(args, self.device)

    def evaluate_positive_model(self, positive_model_type, positive_gnn, positive_num_layers, positive_hidden_size, positive_seed):
        configurations = list(itertools.product(positive_model_type, positive_gnn, positive_num_layers, positive_hidden_size, positive_seed))
        for conf in configurations:
            positive_path = '%s/%s/%s_%s_%s/%s/%s_%s_%s_%s_%s/' % (self.positive_path, self.dataset,int(self.train_size*10), \
                int(self.test_size*10), int(self.val_size*10), self.model_type, conf[0], conf[1], conf[2], conf[3], conf[4])
            positive_name = "positive_model"
            positive_model = th.load('{}/{}'.format(positive_path, positive_name), map_location=th.device('cpu'))
            positive_model = positive_model.to(self.device)
            positive_model.eval()
            logging.info('====================================')
            logging.info('Positive Model | Model Type {} | GNN {} | Num Layers {} | Hidden Size {} | Seed {}'.format(conf[0], conf[1], conf[2], conf[3], conf[4]))
            if self.defense_method == 'grove':
                sus_acc, count = self.evaluator.detect(positive_model, conf[3])
            else:
                sus_acc, count = self.evaluator.detect(positive_model)

            self.pos_acc.append(sus_acc)
            self.pos_count.append(count)

            logging.info('====================================')

            del positive_path
            del positive_model
            del positive_name
            gc.collect()   

    def evaluate_negative_model(self, attack_type, negative_model_type, negative_gnn, negative_num_layers, negative_hidden_size, negative_seed):
        configurations = list(itertools.product(attack_type, negative_model_type, negative_gnn, negative_num_layers, negative_hidden_size, negative_seed))
        for conf in configurations:
            negative_path = '%s/%s/%s_%s_%s/%s/%s/%s_%s_%s_%s_%s/%s_%s_%s_%s_%s/' % (self.negative_path, self.dataset,int(self.train_size*10), \
                int(self.test_size*10), int(self.val_size*10), self.model_type, conf[0], self.target_model_type, self.target_gnn, self.target_num_layers, self.target_hidden_size, self.target_seed, conf[1], conf[2], conf[3], conf[4], conf[5])

            negative_name = "best_fidelity_negative_model"
            negative_model = th.load('{}/{}'.format(negative_path, negative_name), map_location=th.device('cpu'))
            negative_model = negative_model.to(self.device)
            negative_model.eval()
            logging.info('====================================')
            logging.info('Negative Model | Attack Type {} | Model Type {} | GNN {} | Num Layers {} | Hidden Size {} | Seed {}'.format(conf[0], conf[1], conf[2], conf[3], conf[4], conf[5]))
            if self.defense_method == 'grove':
                sus_acc, count = self.evaluator.detect(negative_model, conf[4])
            else: 
                sus_acc, count = self.evaluator.detect(negative_model)
            
            self.neg_acc.append(sus_acc)
            self.neg_count.append(count)
            logging.info('====================================')

            del negative_path
            del negative_model
            del negative_name
            gc.collect()


if __name__ == '__main__':
    args = get_passive_defense_args()
    """
    设置实验种子
    """
    if th.cuda.is_available():
        device = th.device('cuda:%d' % args.gpu)
    else:
        device = th.device('cpu')
    setup_seed(args.defense_seed)

    """
    目标模型训练设置（Transductive或者Inductive）
    """
    if args.transductive:
        args.model_type = 'transductive'
    else:
        args.model_type = 'inductive'

    """
    加载数据集
    """
    DATA_PATH = 'data_split/{}'.format(args.dataset)
    data_processor = GraphGallery(args.dataset, DATA_PATH, device, args.transductive, frac_list = [args.train_size, args.test_size, args.val_size])  
    # print(args)
    g = data_processor.g.to(device)
    node_idx = data_processor.get_valid_idx()
    args.feature_size = data_processor.feature_size
    args.n_classes = data_processor.n_classes
    args.unique_labels = data_processor.get_labels()

    """
    防御模型保存路径
    """
    SAVE_PATH = '%s/%s/%s_%s_%s/%s/%s_%s_%s_%s_%s/' % (args.defense_model_path, args.dataset,int(args.train_size*10), int(args.test_size*10), int(args.val_size*10), args.model_type,\
                args.target_model, args.target_gnn, args.target_num_layers, args.target_hidden_size, args.target_seed)
    args.model_save_path = SAVE_PATH
    os.makedirs(SAVE_PATH, exist_ok=True)

    """
    水印指纹数据保存路径
    """
    DATA_SAVE_PATH = '%s/%s/%s/%s_%s_%s/%s/%s_%s_%s_%s_%s/' % ( args.defense_data_path, args.defense_method,args.dataset,int(args.train_size*10), int(args.test_size*10), int(args.val_size*10), args.model_type,\
                args.target_model, args.target_gnn, args.target_num_layers, args.target_hidden_size, args.target_seed)
    args.data_save_path = DATA_SAVE_PATH
    os.makedirs(DATA_SAVE_PATH, exist_ok=True)

    """
    防御日志保存路径
    """
    if args.verification_generation:
        LOG_SAVE_PATH = '%s/generation/%s/%s/%s_%s_%s/%s/%s_%s_%s_%s_%s'%(args.log_type, args.dataset,int(args.train_size*10), int(args.test_size*10), int(args.val_size*10), args.model_type,\
                args.defense_method, args.target_model, args.target_gnn, args.target_num_layers, args.target_hidden_size, args.target_seed)
    else:
        LOG_SAVE_PATH = '%s/verification/%s/%s/%s_%s_%s/%s/%s_%s_%s_%s_%s'%(args.log_type, args.dataset,int(args.train_size*10), int(args.test_size*10), int(args.val_size*10), args.model_type,\
                args.defense_method, args.target_model, args.target_gnn, args.target_num_layers, args.target_hidden_size, args.target_seed)
    args.log_save_path = LOG_SAVE_PATH
    os.makedirs(LOG_SAVE_PATH, exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format='%(message)s',
        handlers=[
            logging.FileHandler(f"{LOG_SAVE_PATH}/{datetime.now().strftime('%Y_%m_%d_%H_%M_%S')}.log"),
            logging.StreamHandler()
        ]
    )

    if args.verification_generation:
        if args.defense_method == 'my_fingerprinting':
            finger_g = data_processor.get_val().to(device)
            finger_idx = finger_g.nodes()
            experiment = MyFingerprinting(args, finger_g, finger_idx, device)
            experiment.generate_fingerprinting()
        elif args.defense_method == 'my_fingerprinting_v2':
            finger_g = data_processor.get_val().to(device)
            finger_idx = finger_g.nodes()
            experiment = MyFingerprintingv2(args, finger_g, finger_idx, device)
            experiment.generate_fingerprinting()
        elif args.defense_method == 'my_fingerprinting_baseline':
            experiment = MyFingerprintingBaseline(args, device)
            experiment.generate_fingerprinting()
        elif args.defense_method == 'watermark':
            experiment =  BackdoorWatermark(args, device)
            experiment.generate_watermark()
            experiment.retrain_target()
        elif args.defense_method == 'grove':
            experiment = GROVE(args, device)
            experiment.train_classfier()
    else:
        logging.info("Target GNN : {} | Encode Option : {} | Dataset : {} | Model Type : {} |  Defense Method : {} | Node Budget : {} | Edge Budget : {}".format(args.target_gnn, args.encode_option, args.dataset, args.model_type, args.defense_method, args.node_budget, args.edge_budget))
        finger_g = data_processor.get_val().to(device)
        finger_idx = finger_g.nodes()
        evaluator = EvaluationModelLoader(args, finger_g, finger_idx, device)
        positive_model_type = ['MPNN']
        positive_gnn = ['gcn']
        positive_num_layers = [2, 3, 4]
        positive_hidden_size = [128, 256, 512]
        positive_seed = [101, 201]

        # attack_type = ['my_attack', 'my_attack_slaps', 'my_attack_competitive']
        # negative_model_type = ['MPNN'] 
        # negative_gnn = ['gcn', 'sage', 'gat']
        # negative_num_layers = [2, 3, 4]
        # negative_hidden_size = [128, 256, 512]
        # negative_seed = [42]

        attack_type = ['my_attack', 'my_attack_slaps', 'my_attack_competitive']
        negative_model_type = ['MPNN'] 
        negative_gnn = ['gcn']
        negative_num_layers = [2, 3, 4]
        negative_hidden_size = [128, 256, 512]
        negative_seed = [42]


        evaluator.evaluate_positive_model(positive_model_type, positive_gnn, positive_num_layers, positive_hidden_size, positive_seed)
        evaluator.evaluate_negative_model(attack_type, negative_model_type, negative_gnn, negative_num_layers, negative_hidden_size, negative_seed)

        TP = sum(evaluator.neg_acc)
        TN = sum(evaluator.pos_count) - sum(evaluator.pos_acc)
        FP = sum(evaluator.pos_acc)
        FN = sum(evaluator.neg_count) - sum(evaluator.neg_acc)

        accuracy = (TP + TN) / (TP + TN + FP + FN) if (TP + TN + FP + FN) > 0 else 0
        precision = TP / (TP + FP) if (TP + FP) > 0 else 0
        recall = TP / (TP + FN) if (TP + FN) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

        t_stat_1, p_value_1 = stats.ttest_1samp(np.array(evaluator.neg_acc) / evaluator.pos_count[0], 0.8, alternative='greater')
        t_stat_2, p_value_2 = stats.ttest_1samp(np.array(evaluator.pos_acc) / evaluator.pos_count[0], 0.4, alternative='less')

        logging.info('Accuracy: {:.4f} | Precision: {:.4f} | Recall: {:.4f} | F1: {:.4f}'.format(accuracy, precision, recall, f1))
        logging.info("Pos Acc: {:.4f} | Neg Acc: {:.4f} | Pos P Value: {:.4f} | Neg P Value: {:.4f}".format(
            sum(evaluator.pos_acc) / len(evaluator.pos_acc) / evaluator.pos_count[0], 
            sum(evaluator.neg_acc) / len(evaluator.neg_acc) / evaluator.pos_count[0],
            p_value_2,   
            p_value_1
        ))