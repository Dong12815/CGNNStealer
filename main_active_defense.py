import argparse
import pickle
import warnings
import os
import logging
from utils.util import setup_seed
from utils.dataset import GraphGallery
from datetime import datetime
from cli_parser import get_active_defense_args
import torch as th
from defense_methods.active.evaluator import DetectionEvaluator

os.environ["OMP_NUM_THREADS"] = '2'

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

if __name__ == '__main__':
    args = get_active_defense_args()
    
    setup_seed(args.defense_seed)

    if th.cuda.is_available():
        device = th.device('cuda:%d' % args.gpu)
    else:
        device = th.device('cpu')
    
    if args.evaluation:
        args.defense_method = 'evaluation'

    """
    目标模型训练设置（Transductive或者Inductive）,检测实验配置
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
    g = data_processor.g.to(device)
    args.feature_size = data_processor.feature_size
    args.n_classes = data_processor.n_classes
    args.unique_labels = data_processor.get_labels()

    """
    获取测试数据
    """
    test_g = data_processor.get_test()
    test_g = test_g.to(device)
    test_idx = data_processor.get_test_idx()

    """
    防御模型保存路径
    """
    SAVE_PATH = '%s/%s/%s_%s_%s/%s/%s_%s_%s_%s_%s/' % (args.defense_model_path, args.dataset,int(args.train_size*10), int(args.test_size*10),\
                int(args.val_size*10), args.model_type,args.target_model, args.target_gnn, args.target_num_layers, args.target_hidden_size, args.target_seed)
    args.model_save_path = SAVE_PATH
    os.makedirs(SAVE_PATH, exist_ok=True)

    if args.evaluation:
        args.defense_model_path = SAVE_PATH

    """
    训练数据保存路径
    """
    DATA_SAVE_PATH = '%s/%s/%s/%s_%s_%s/%s/%s_%s_%s_%s_%s/' % (args.defense_data_path, args.defense_method, args.dataset,int(args.train_size*10), int(args.test_size*10),\
                int(args.val_size*10), args.model_type, args.target_model, args.target_gnn, args.target_num_layers, args.target_hidden_size, args.target_seed)
    args.data_save_path = DATA_SAVE_PATH
    os.makedirs(DATA_SAVE_PATH, exist_ok=True)

    """
    防御日志保存路径
    """
    LOG_SAVE_PATH = '%s/%s/%s_%s_%s/%s/%s/%s_%s_%s_%s_%s/'%(args.log_type, args.dataset,int(args.train_size*10), int(args.test_size*10),\
                int(args.val_size*10), args.model_type, args.defense_method, args.target_model, args.target_gnn,args.target_num_layers, args.target_hidden_size, args.target_seed)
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

    if args.evaluation:
        mapping_option = "True" if args.use_mapping else "False"
        classification_option = "True" if args.classification else "False"
        logging.info("Target GNN : {} | Use Mapping : {} | Enocde Option: {} | Dataset : {} | Model Type : {} |  Defense Model Type : {} | Classification : {}".format(args.target_gnn, mapping_option, args.encode_option, args.dataset, args.model_type, args.defense_model, classification_option))
        evaluator = DetectionEvaluator(args, g, test_g, test_idx, device)
        if not args.load_data:
            evaluator.data_preparation(args)
        # evaluator.init_defense_model(args)
        evaluator.evaluate(args)
    else:
        if args.defense_method == 'my_detection':
            from defense_methods.active.my_detection import MyDetectionTrainer
            experiment = MyDetectionTrainer(args, g, device)
            experiment.train_detection_model()
        elif args.defense_method == 'seat':
            from defense_methods.active.seat import SeatTrainer
            experiment =  SeatTrainer(args, g, device)
            experiment.train_detection_model()
        elif args.defense_method == 'fdinet':
            from defense_methods.active.fdinet import FdinetTrainer
            experiment = FdinetTrainer(args, g, device)
            experiment.train_detection_model()
    