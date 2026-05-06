import os
os.environ["OMP_NUM_THREADS"] = '1'
import torch as th
import torch.optim as optim
import json
from defense_models.target_model import TargetModel
from cli_parser import get_attack_args
from utils.dataset import GraphGallery, ObgnArxiv
from utils.util import setup_seed
import pickle
import warnings
import logging
from models.mpnn import MPNN
from models.GraphMLP import GraphMLP
from utils.attack_util import training_epoch_calculation
from attack_models.generator import FeatureGenerator
from attack_models.contrastive_generator import StructureGenerator, GraphEncoder
from attack_models.slaps_generator import StructureLearner
from attack_methods.random_baseline import RandomBaseline
from attack_methods.attack_zero import AttackZero
from attack_methods.attack_one import AttackOne
from attack_methods.attack_two import AttackTwo
from attack_methods.attack_three import AttackThree
from attack_methods.my_attack import MyAttack
from attack_methods.my_attack_competitive import MyAttackCompetitive
from attack_methods.my_attack_slaps import MyAttackSlaps
from attack_methods.normal_query import NormalQuery
from datetime import datetime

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
    args = get_attack_args()
    """
    设置实验种子
    """
    setup_seed(args.attack_seed)

    """
    获取GPU信息
    """
    if th.cuda.is_available():
        device = th.device('cuda:%d' % args.gpu)
    else:
        device = th.device('cpu')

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
    if args.dataset == "ogbn-arxiv":
        data_processor = ObgnArxiv(transductive=args.transductive)
    else:
        DATA_PATH = 'data_split/{}'.format(args.dataset)
        data_processor = GraphGallery(args.dataset, DATA_PATH, device, args.transductive, frac_list = [args.train_size, args.test_size, args.val_size])
    
    """
    获取原始图数据，节点特征维度，分类类别数，分类类别
    """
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
    模型保存路径
    """
    if args.neg_model:
        SAVE_PATH = '%s/%s/%s_%s_%s/%s/%s/%s_%s_%s_%s_%s/%s_%s_%s_%s_%s/' % (args.negative_path, args.dataset,int(args.train_size*10), int(args.test_size*10), int(args.val_size*10),\
            args.model_type,args.experiment_type,args.target_model, args.target_gnn, args.target_num_layers, args.target_hidden_size, args.target_seed, args.surrogate_model, args.surrogate_gnn, args.surrogate_num_layers, args.surrogate_hidden_size, args.attack_seed)
    else:
        SAVE_PATH = '%s/%s/%s_%s_%s/%s/%s/%s_%s_%s_%s_%s/%s_%s_%s_%s_%s/' % (args.surrogate_path, args.dataset,int(args.train_size*10), int(args.test_size*10), int(args.val_size*10),\
            args.model_type,args.experiment_type,args.target_model, args.target_gnn, args.target_num_layers, args.target_hidden_size, args.target_seed, args.surrogate_model, args.surrogate_gnn, args.surrogate_num_layers, args.surrogate_hidden_size, args.attack_seed)
    os.makedirs(SAVE_PATH, exist_ok=True)

    """
    查询图保存路径
    """
    DATA_SAVE_PATH = '%s/%s/%s_%s_%s/%s/%s/%s_%s_%s_%s_%s/' % (args.query_save_path, args.dataset,int(args.train_size*10), int(args.test_size*10), int(args.val_size*10), args.model_type,\
            args.experiment_type, args.target_model, args.target_gnn,  args.target_num_layers, args.target_hidden_size, args.target_seed)
    os.makedirs(DATA_SAVE_PATH, exist_ok=True)

    """
    加载防御模型
    """
    args.defense_model_path = '%s/%s/%s_%s_%s/%s/%s_%s_%s_%s_%s/' % (args.detector_path, args.dataset, int(args.train_size*10), int(args.test_size*10), int(args.val_size*10),args.model_type,\
                args.target_model, args.target_gnn, args.target_num_layers, args.target_hidden_size, args.target_seed)

    """
    创建日志
    """

    """
    日志保存路径
    """
    LOG_SAVE_PATH = '%s/%s/%s_%s_%s/%s/%s/%s_%s_%s_%s_%s/%s_%s_%s_%s_%s/'%(args.log_type, args.dataset,int(args.train_size*10), int(args.test_size*10), int(args.val_size*10), args.model_type,\
            args.experiment_type, args.target_model, args.target_gnn, args.target_num_layers, args.target_hidden_size, args.target_seed, args.surrogate_model, args.surrogate_gnn, args.surrogate_num_layers, args.surrogate_hidden_size, args.attack_seed)
    os.makedirs(LOG_SAVE_PATH, exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format='%(message)s',
        handlers=[
            logging.FileHandler(f"{LOG_SAVE_PATH}/{args.surrogate_model}_{args.surrogate_gnn}_{args.surrogate_num_layers}_{args.surrogate_hidden_size}_{args.attack_seed}_{datetime.now().strftime('%Y_%m_%d_%H_%M_%S')}.log"),
            logging.StreamHandler()
        ]
    )

    """
    获取目标模型
    """
    TARGET_MODEL_PATH = '%s/%s/%s_%s_%s/%s/%s_%s_%s_%s_%s/' % (args.target_path, args.dataset,int(args.train_size*10), int(args.test_size*10), int(args.val_size*10), args.model_type, args.target_model, args.target_gnn, args.target_num_layers, args.target_hidden_size, args.target_seed)
    TARGET_MODEL_NAME = 'wm_target_model' if args.wm_target else 'target_model'
    target_model = th.load(TARGET_MODEL_PATH+TARGET_MODEL_NAME,map_location=th.device('cpu'))
    
    target_args = pickle.load(open(TARGET_MODEL_PATH + '/model_args'.format(args.dataset), 'rb'))
    
    """
    用目标模型类包装目标模型
    """
    target_model = TargetModel(args, target_model, device)
    target_model = target_model.to(device)

    logging.info(f"\n\t\tTraining with {args.target_model} as a Target\n") 
    
    """
    计算目标模型准确率
    """
    if args.transductive:
        with th.no_grad():
            target_preds, _ = target_model(g, g.ndata['features'])
        target_test_labels = th.argmax(target_preds[test_idx], dim = 1)
        target_acc = (target_test_labels == g.ndata['labels'][test_idx]).float().mean()
    else:
        with th.no_grad():
            target_preds, _ = target_model(test_g, test_g.ndata['features'])
        target_test_labels = th.argmax(target_preds, dim = 1)
        target_acc = (target_test_labels == test_g.ndata['labels']).float().mean()

    logging.info("Target Model {} | GNN {} | Dataset {}".format(args.target_model, args.target_gnn, args.dataset))
    logging.info("Target Model Accuracy:{:.4f}".format(target_acc))
    
    """
    获取替代模型
    """
    if args.surrogate_model == 'MPNN':
        surrogate_model = MPNN(args.feature_size, args.surrogate_hidden_size, args.n_classes, local_layers=args.surrogate_num_layers,
            in_dropout=args.in_dropout, dropout=args.dropout,
            heads=args.num_heads, pre_ln=args.pre_ln,
            bn=args.bn, res=args.res, ln=args.ln, jk=args.jk, attn_drop = args.attn_drop, use_attn_drop = args.use_attn_drop, gnn = args.gnn).to(device)
    else:
        surrogate_model = GraphMLP(args.feature_size, args.surrogate_hidden_size, args.n_classes, args.surrogate_num_layers, args.dropout)
    
    training_epoch_calculation(args)

    """
    执行攻击
    """
    if args.experiment_type == 'attack_zero':
        """
        使用目标模型训练数据执行攻击
        """
        # query_g = data_processor.get_query(ratio = args.query_ratio)
        query_g = data_processor.get_train()
        query_g = query_g.to(device)
        test_graph = g if args.transductive else test_g
        test_graph = test_graph.to(device)

        experiment = AttackZero(args.transductive, surrogate_model, target_model, query_g, test_graph, test_idx, args.surrogate_lr,\
                         args.s_step, args.save_model, SAVE_PATH, args.neg_model, device)
        surrogate_model, best_accuracy, best_fidelity = experiment.attack(args.num_epochs)
        result_msg = "Best Accuracy: {:.4%}, Best Fidelity: {:.4%}".format(best_accuracy,best_fidelity)
        logging.info(result_msg)
    elif args.experiment_type == 'random_baseline':
        """
        使用随机生成数据执行攻击
        """
        generator = FeatureGenerator(args.nz, args.generator_dropout, args.feature_size)
        # print(args.batch_size, args.nz, args.generator_dropout, args.feature_size)
        # print(args.connection, args.k, args.knn_metrics, args.thresholds)
        generator = generator.to(device)
        test_graph = g if args.transductive else test_g
        test_graph = test_graph.to(device)

        experiment = RandomBaseline(args.transductive, surrogate_model, generator, target_model, test_graph, test_idx, args.nz, args.batch_size,\
                 args.connection, args.k, args.knn_metrics, args.thresholds, args.surrogate_lr, args.generator_lr, args.s_step, args.g_step,\
                 args.log_detail, args.save_model, args.save_query, SAVE_PATH, DATA_SAVE_PATH, args.neg_model, device)
        surrogate_model, best_accuracy, best_fidelity, best_accuracy_query_count,  best_fidelity_query_count = experiment.attack(args.num_epochs)
        result_msg = "Best Accuracy: {:.4%}, Query Count: {}, Best Fidelity: {:.4%}, Query Count: {}".format(best_accuracy,best_accuracy_query_count,best_fidelity,best_fidelity_query_count)
        logging.info(result_msg)
    elif args.experiment_type == 'attack_one':
        """
        baseline: STEALGNN Attack One（结构生成方式包括KNN和SLAPs两种）
        """
        structure_learner = None
        """
        如果使用slaps结构生成方法，则定义结构生成器
        """
        if args.use_slaps:
            structure_learner = StructureLearner(args.slaps_layers, args.feature_size, args.feature_size, args.feature_size,\
                    args.feature_size, args.surrogate_hidden_size, args.feature_size, args.slaps_k, args.slaps_knn_metrics, 'relu', args.slaps_elu_i, False, args.slaps_mlp_act, args.slaps_dropout, args.slaps_dropout_adj)
            structure_learner = structure_learner.to(device)

        generator = FeatureGenerator(args.nz, args.generator_dropout, args.feature_size)
        generator = generator.to(device)
        test_graph = g if args.transductive else test_g
        test_graph = test_graph.to(device)
        is_ogb = (args.dataset == 'ogbn-arxiv')

        experiment = AttackOne(args.transductive, surrogate_model, generator, structure_learner, target_model, args.n_classes, test_graph, test_idx, args.nz, args.batch_size, \
             args.connection, args.slaps_k, args.knn_metrics, args.thresholds, args.surrogate_lr, args.generator_lr, args.slaps_adj_lr, args.s_step, args.g_step, \
             args.slaps_iters, args.epsilon, args.num_directions, args.pos_mask_ratio, args.neg_mask_ratio, is_ogb, args.use_slaps,\
             args.save_model, args.save_query, SAVE_PATH, DATA_SAVE_PATH, args.neg_model, args.log_detail, device)

        surrogate_model, best_accuracy, best_fidelity, best_accuracy_query_count,  best_fidelity_query_count = experiment.attack(args.num_epochs)
        
        result_msg = "Best Accuracy: {:.4%}, Query Count: {}, Best Fidelity: {:.4%}, Query Count: {}".format(best_accuracy,best_accuracy_query_count,best_fidelity,best_fidelity_query_count)
        logging.info(result_msg)
    elif args.experiment_type == 'attack_two':
        """
        baseline: STEALGNN Attack Two（结构生成方式包括KNN和SLAPs两种）
        """
        structure_learner = None
        """
        如果使用slaps结构生成方法，则定义结构生成器
        """
        if args.use_slaps:
            structure_learner = StructureLearner(args.slaps_layers, args.feature_size, args.feature_size, args.feature_size,\
                    args.feature_size, args.surrogate_hidden_size, args.feature_size, args.slaps_k, args.slaps_knn_metrics, 'relu', args.slaps_elu_i, False, args.slaps_mlp_act, args.slaps_dropout, args.slaps_dropout_adj)
            structure_learner = structure_learner.to(device)

        generator = FeatureGenerator(args.nz, args.generator_dropout, args.feature_size)
        generator = generator.to(device)
        test_graph = g if args.transductive else test_g
        test_graph = test_graph.to(device)
        is_ogb = (args.dataset == 'ogbn-arxiv')
        experiment = AttackTwo(args.transductive, surrogate_model, generator, structure_learner, target_model, args.n_classes, test_graph, test_idx, args.nz, args.batch_size, \
             args.connection, args.slaps_k, args.knn_metrics, args.thresholds, args.surrogate_lr, args.generator_lr, args.slaps_adj_lr, args.s_step, args.g_step,\
             args.slaps_iters, args.pos_mask_ratio, args.neg_mask_ratio, is_ogb, args.use_slaps,args.save_model, args.save_query, SAVE_PATH, DATA_SAVE_PATH,\
             args.neg_model, args.log_detail, device)
        surrogate_model, best_accuracy, best_fidelity, best_accuracy_query_count,  best_fidelity_query_count = experiment.attack(args.num_epochs)
        result_msg = "Best Accuracy: {:.4%}, Query Count: {}, Best Fidelity: {:.4%}, Query Count: {}".format(best_accuracy,best_accuracy_query_count,best_fidelity,best_fidelity_query_count)
        logging.info(result_msg)
    elif args.experiment_type == 'attack_three':
        """
        baseline: STEALGNN Attack Three（结构生成方式包括KNN和SLAPs两种）
        """
        structure_learner = None
        """
        如果使用slaps结构生成方法，则定义结构生成器
        """
        if args.use_slaps:
            structure_learner = StructureLearner(args.slaps_layers, args.feature_size, args.feature_size, args.feature_size,\
                    args.feature_size, args.surrogate_hidden_size, args.feature_size, args.slaps_k, args.slaps_knn_metrics, 'relu', args.slaps_elu_i, False, args.slaps_mlp_act, args.slaps_dropout, args.slaps_dropout_adj)
            structure_learner = structure_learner.to(device)
        
        if args.surrogate_model == 'MPNN':
            surrogate_model2 = MPNN(args.feature_size, args.surrogate_hidden_size, args.n_classes, local_layers=args.surrogate_num_layers,
                in_dropout=args.in_dropout, dropout=args.dropout,
                heads=args.num_heads, pre_ln=args.pre_ln,
                bn=args.bn, res=args.res, ln=args.ln, jk=args.jk, attn_drop = args.attn_drop, use_attn_drop = args.use_attn_drop, gnn = args.gnn).to(device)
        else:
            surrogate_model2 = GraphMLP(args.feature_size, args.surrogate_hidden_size, args.n_classes, args.surrogate_num_layers, args.dropout)

        generator = FeatureGenerator(args.nz, args.generator_dropout, args.feature_size)
        generator = generator.to(device)
        test_graph = g if args.transductive else test_g
        test_graph = test_graph.to(device)
        is_ogb = (args.dataset == 'ogbn-arxiv')

        experiment = AttackThree(args.transductive, surrogate_model, surrogate_model2, generator, structure_learner, target_model, args.n_classes, test_graph, test_idx, args.nz, args.batch_size, \
             args.connection, args.slaps_k, args.knn_metrics, args.thresholds, args.surrogate_lr, args.generator_lr,args.slaps_adj_lr, args.s_step, args.g_step,\
             args.slaps_iters, args.pos_mask_ratio, args.neg_mask_ratio, is_ogb, args.use_slaps,args.save_model, args.save_query, SAVE_PATH, DATA_SAVE_PATH,\
             args.neg_model, args.log_detail, device)
        surrogate_model, best_accuracy, best_fidelity, best_accuracy_query_count,  best_fidelity_query_count = experiment.attack(args.num_epochs)
        result_msg = "Best Accuracy: {:.4%}, Query Count: {}, Best Fidelity: {:.4%}, Query Count: {}".format(best_accuracy,best_accuracy_query_count,best_fidelity,best_fidelity_query_count)
        logging.info(result_msg)
    elif args.experiment_type == 'my_attack':
        """
        CGNNStealer方法
        """
        feature_generator = FeatureGenerator(args.nz, args.generator_dropout, args.feature_size)
        structure_generator =  StructureGenerator(args.contrastive_layers, args.feature_size, args.contrastive_k, args.knn_metrics, args.thresholds, args.contrastive_elu_i, args.contrastive_act)
        encoder = GraphEncoder(args.surrogate_num_layers, args.feature_size, args.surrogate_hidden_size, args.surrogate_hidden_size, args.surrogate_hidden_size, args.contrastive_dropout, args.contrastive_dropout_adj)
        feature_generator = feature_generator.to(device)
        structure_generator = structure_generator.to(device)
        encoder = encoder.to(device)

        test_graph = g if args.transductive else test_g
        test_graph = test_graph.to(device)
        experiment = MyAttack(args.transductive, surrogate_model, feature_generator, structure_generator, encoder, target_model, args.n_classes, args.unique_labels, test_graph, test_idx, args.nz, args.batch_size,\
                    args.connection, args.k, args.knn_metrics, args.thresholds, args.surrogate_lr, args.generator_lr, args.contrastive_generator_lr, args.contrastive_encoder_lr, args.maskfeat_rate,\
                    args.s_step, args.g_step, args.contrastive_iters, args.anchor_update, args.anchor_update_step, args.alpha, args.replay_every, True, True, True, args.save_model, args.save_query, SAVE_PATH, DATA_SAVE_PATH,\
                    args.neg_model, args.log_detail, device)
        surrogate_model, best_accuracy, best_fidelity, best_accuracy_query_count,  best_fidelity_query_count = experiment.attack(args.num_epochs)
        result_msg = "Best Accuracy: {:.4%}, Query Count: {}, Best Fidelity: {:.4%}, Query Count: {}".format(best_accuracy,best_accuracy_query_count,best_fidelity,best_fidelity_query_count)
        logging.info(result_msg)
    elif args.experiment_type == 'ablation_one':
        """
        CGNNStealer方法消融（KNN图结构生成+无子图重放训练）
        """
        feature_generator = FeatureGenerator(args.nz, args.generator_dropout, args.feature_size)
        structure_generator =  StructureGenerator(args.contrastive_layers, args.feature_size, args.contrastive_k, args.knn_metrics, args.thresholds, args.contrastive_elu_i, args.contrastive_act)
        encoder = GraphEncoder(args.surrogate_num_layers, args.feature_size, args.surrogate_hidden_size, args.surrogate_hidden_size, args.surrogate_hidden_size, args.contrastive_dropout, args.contrastive_dropout_adj)
        feature_generator = feature_generator.to(device)
        structure_generator = structure_generator.to(device)
        encoder = encoder.to(device)

        test_graph = g if args.transductive else test_g
        test_graph = test_graph.to(device)
        experiment = MyAttack(args.transductive, surrogate_model, feature_generator, structure_generator, encoder, target_model, args.n_classes, args.unique_labels, test_graph, test_idx, args.nz, args.batch_size,\
                    args.connection, args.k, args.knn_metrics, args.thresholds, args.surrogate_lr, args.generator_lr, args.contrastive_generator_lr, args.contrastive_encoder_lr, args.maskfeat_rate,\
                    args.s_step, args.g_step, args.contrastive_iters, args.anchor_update, args.anchor_update_step, args.alpha, args.replay_every, False, False, False, args.save_model, args.save_query, SAVE_PATH, DATA_SAVE_PATH,\
                    args.neg_model, args.log_detail, device)
        surrogate_model, best_accuracy, best_fidelity, best_accuracy_query_count,  best_fidelity_query_count = experiment.attack(args.num_epochs)
        result_msg = "Best Accuracy: {:.4%}, Query Count: {}, Best Fidelity: {:.4%}, Query Count: {}".format(best_accuracy,best_accuracy_query_count,best_fidelity,best_fidelity_query_count)
        logging.info(result_msg)
    elif args.experiment_type == 'ablation_two':
        """
        CGNNStealer方法消融（无子图重放训练）
        """
        feature_generator = FeatureGenerator(args.nz, args.generator_dropout, args.feature_size)
        structure_generator =  StructureGenerator(args.contrastive_layers, args.feature_size, args.contrastive_k, args.knn_metrics, args.thresholds, args.contrastive_elu_i, args.contrastive_act)
        encoder = GraphEncoder(args.surrogate_num_layers, args.feature_size, args.surrogate_hidden_size, args.surrogate_hidden_size, args.surrogate_hidden_size, args.contrastive_dropout, args.contrastive_dropout_adj)
        feature_generator = feature_generator.to(device)
        structure_generator = structure_generator.to(device)
        encoder = encoder.to(device)

        test_graph = g if args.transductive else test_g
        test_graph = test_graph.to(device)
        experiment = MyAttack(args.transductive, surrogate_model, feature_generator, structure_generator, encoder, target_model, args.n_classes, args.unique_labels, test_graph, test_idx, args.nz, args.batch_size,\
                 args.connection, args.k, args.knn_metrics, args.thresholds, args.surrogate_lr, args.generator_lr, args.contrastive_generator_lr, args.contrastive_encoder_lr, args.maskfeat_rate,\
                      args.s_step, args.g_step, args.contrastive_iters, args.anchor_update, args.anchor_update_step, args.alpha, args.replay_every, True, False, False, args.save_model, args.save_query, SAVE_PATH, DATA_SAVE_PATH,\
                    args.neg_model, args.log_detail, device)
        surrogate_model, best_accuracy, best_fidelity, best_accuracy_query_count,  best_fidelity_query_count = experiment.attack(args.num_epochs)
        result_msg = "Best Accuracy: {:.4%}, Query Count: {}, Best Fidelity: {:.4%}, Query Count: {}".format(best_accuracy,best_accuracy_query_count,best_fidelity,best_fidelity_query_count)
        logging.info(result_msg)
    elif args.experiment_type == 'ablation_three':
        """
        CGNNStealer方法消融（有子图重放训练，但未对节点进行筛选）
        """
        feature_generator = FeatureGenerator(args.nz, args.generator_dropout, args.feature_size)
        structure_generator =  StructureGenerator(args.contrastive_layers, args.feature_size, args.contrastive_k, args.knn_metrics, args.thresholds, args.contrastive_elu_i, args.contrastive_act)
        encoder = GraphEncoder(args.surrogate_num_layers, args.feature_size, args.surrogate_hidden_size, args.surrogate_hidden_size, args.surrogate_hidden_size, args.contrastive_dropout, args.contrastive_dropout_adj)
        feature_generator = feature_generator.to(device)
        structure_generator = structure_generator.to(device)
        encoder = encoder.to(device)

        test_graph = g if args.transductive else test_g
        test_graph = test_graph.to(device)
        experiment = MyAttack(args.transductive, surrogate_model, feature_generator, structure_generator, encoder, target_model, args.n_classes, args.unique_labels, test_graph, test_idx, args.nz, args.batch_size,\
                 args.connection, args.k, args.knn_metrics, args.thresholds, args.surrogate_lr, args.generator_lr, args.contrastive_generator_lr, args.contrastive_encoder_lr, args.maskfeat_rate,\
                      args.s_step, args.g_step, args.contrastive_iters, args.anchor_update, args.anchor_update_step, args.alpha, args.replay_every, True, True, False, args.save_model, args.save_query, SAVE_PATH, DATA_SAVE_PATH,\
                    args.neg_model, args.log_detail, device)
        surrogate_model, best_accuracy, best_fidelity, best_accuracy_query_count,  best_fidelity_query_count = experiment.attack(args.num_epochs)
        result_msg = "Best Accuracy: {:.4%}, Query Count: {}, Best Fidelity: {:.4%}, Query Count: {}".format(best_accuracy,best_accuracy_query_count,best_fidelity,best_fidelity_query_count)
        logging.info(result_msg)
    elif args.experiment_type == 'my_attack_competitive':
        """
        CGNNStealer方法对比（将cooperative method替换为competitive method）
        """
        feature_generator = FeatureGenerator(args.nz, args.generator_dropout, args.feature_size)
        structure_generator =  StructureGenerator(args.contrastive_layers, args.feature_size, args.contrastive_k, args.knn_metrics, args.thresholds, args.contrastive_elu_i, args.contrastive_act)
        encoder = GraphEncoder(args.surrogate_num_layers, args.feature_size, args.surrogate_hidden_size, args.surrogate_hidden_size, args.surrogate_hidden_size, args.contrastive_dropout, args.contrastive_dropout_adj)
        
        if args.surrogate_model == 'MPNN':
            surrogate_model2 = MPNN(args.feature_size, args.surrogate_hidden_size, args.n_classes, local_layers=args.surrogate_num_layers,
                in_dropout=args.in_dropout, dropout=args.dropout,
                heads=args.num_heads, pre_ln=args.pre_ln,
                bn=args.bn, res=args.res, ln=args.ln, jk=args.jk, attn_drop = args.attn_drop, use_attn_drop = args.use_attn_drop, gnn = args.gnn).to(device)
        else:
            surrogate_model2 = GraphMLP(args.feature_size, args.surrogate_hidden_size, args.n_classes, args.surrogate_num_layers, args.dropout)
        
        feature_generator = feature_generator.to(device)
        structure_generator = structure_generator.to(device)
        encoder = encoder.to(device)
        surrogate_model2 = surrogate_model2.to(device)

        test_graph = g if args.transductive else test_g
        test_graph = test_graph.to(device)

        experiment = MyAttackCompetitive(args.transductive, surrogate_model, surrogate_model2, feature_generator, structure_generator, encoder, target_model, args.n_classes, args.unique_labels, test_graph, test_idx, args.nz, args.batch_size,\
                    args.connection, args.k, args.knn_metrics, args.thresholds, args.surrogate_lr, args.generator_lr, args.contrastive_generator_lr, args.contrastive_encoder_lr, args.maskfeat_rate,\
                        args.s_step, args.g_step, args.contrastive_iters, args.anchor_update, args.anchor_update_step, args.alpha, args.replay_every, True, args.save_model, args.save_query, SAVE_PATH, DATA_SAVE_PATH,\
                    args.neg_model, args.log_detail,device)

        surrogate_model, best_accuracy, best_fidelity, best_accuracy_query_count, best_fidelity_query_count = experiment.attack(args.num_epochs)
        result_msg = "Best Accuracy: {:.4%}, Query Count: {}, Best Fidelity: {:.4%}, Query Count: {}".format(best_accuracy,best_accuracy_query_count,best_fidelity,best_fidelity_query_count)
        logging.info(result_msg)
    elif args.experiment_type == 'my_attack_competitive_ablation_one':
        """
        CGNNStealer方法对比（将cooperative method替换为competitive method,且消融子图重放）
        """
        feature_generator = FeatureGenerator(args.nz, args.generator_dropout, args.feature_size)
        structure_generator =  StructureGenerator(args.contrastive_layers, args.feature_size, args.contrastive_k, args.knn_metrics, args.thresholds, args.contrastive_elu_i, args.contrastive_act)
        encoder = GraphEncoder(args.surrogate_num_layers, args.feature_size, args.surrogate_hidden_size, args.surrogate_hidden_size, args.surrogate_hidden_size, args.contrastive_dropout, args.contrastive_dropout_adj)
        
        if args.surrogate_model == 'MPNN':
            surrogate_model2 = MPNN(args.feature_size, args.surrogate_hidden_size, args.n_classes, local_layers=args.surrogate_num_layers,
                in_dropout=args.in_dropout, dropout=args.dropout,
                heads=args.num_heads, pre_ln=args.pre_ln,
                bn=args.bn, res=args.res, ln=args.ln, jk=args.jk, attn_drop = args.attn_drop, use_attn_drop = args.use_attn_drop, gnn = args.gnn).to(device)
        else:
            surrogate_model2 = GraphMLP(args.feature_size, args.surrogate_hidden_size, args.n_classes, args.surrogate_num_layers, args.dropout)
        
        feature_generator = feature_generator.to(device)
        structure_generator = structure_generator.to(device)
        encoder = encoder.to(device)
        surrogate_model2 = surrogate_model2.to(device)

        test_graph = g if args.transductive else test_g
        test_graph = test_graph.to(device)

        experiment = MyAttackCompetitive(args.transductive, surrogate_model, surrogate_model2, feature_generator, structure_generator, encoder, target_model, args.n_classes, args.unique_labels, test_graph, test_idx, args.nz, args.batch_size,\
                    args.connection, args.k, args.knn_metrics, args.thresholds, args.surrogate_lr, args.generator_lr, args.contrastive_generator_lr, args.contrastive_encoder_lr, args.maskfeat_rate,\
                    args.s_step, args.g_step, args.contrastive_iters, args.anchor_update, args.anchor_update_step, args.alpha, args.replay_every, False, args.save_model, args.save_query, SAVE_PATH, DATA_SAVE_PATH,\
                    args.neg_model, args.log_detail,device)

        surrogate_model, best_accuracy, best_fidelity, best_accuracy_query_count, best_fidelity_query_count = experiment.attack(args.num_epochs)
        result_msg = "Best Accuracy: {:.4%}, Query Count: {}, Best Fidelity: {:.4%}, Query Count: {}".format(best_accuracy,best_accuracy_query_count,best_fidelity,best_fidelity_query_count)
        logging.info(result_msg) 
    elif args.experiment_type == 'my_attack_slaps':
        """
        CGNNStealer方法对比（将contrastive结构学习替换为slaps结构学习）
        """
        feature_generator = FeatureGenerator(args.nz, args.generator_dropout, args.feature_size)
        structure_learner = StructureLearner(args.slaps_layers, args.feature_size, args.feature_size, args.feature_size,\
                    args.feature_size, args.surrogate_hidden_size, args.feature_size, args.slaps_k, args.slaps_knn_metrics, 'relu', args.slaps_elu_i, False, args.slaps_mlp_act, args.slaps_dropout, args.slaps_dropout_adj)
        test_graph = g if args.transductive else test_g
        
        feature_generator = feature_generator.to(device)
        structure_learner = structure_learner.to(device)
        test_graph = test_graph.to(device)
        is_ogb = (args.dataset == 'ogbn-arxiv')

        experiment = MyAttackSlaps(args.transductive, surrogate_model, feature_generator, structure_learner, target_model, args.n_classes, args.unique_labels, test_graph, test_idx, args.nz, args.batch_size,\
                    args.connection, args.k, args.knn_metrics, args.thresholds, args.surrogate_lr, args.generator_lr, args.slaps_adj_lr, \
                        args.s_step, args.g_step, args.slaps_iters, args.pos_mask_ratio, args.neg_mask_ratio, args.alpha, args.replay_every, True, True,\
                        is_ogb, args.save_model, args.save_query, SAVE_PATH, DATA_SAVE_PATH, args.neg_model, args.log_detail,device)

        surrogate_model, best_accuracy, best_fidelity, best_accuracy_query_count, best_fidelity_query_count = experiment.attack(args.num_epochs)
        result_msg = "Best Accuracy: {:.4%}, Query Count: {}, Best Fidelity: {:.4%}, Query Count: {}".format(best_accuracy,best_accuracy_query_count,best_fidelity,best_fidelity_query_count)
        logging.info(result_msg)  
    elif args.experiment_type == 'normal_query':
        experiment = NormalQuery(g, target_model, device)
        experiment.attack(args.num_epochs)
