import argparse
import os

def get_attack_args(approx_grad = True, set_total_query_budget = True, defense_use = False):
    parser = argparse.ArgumentParser()
    """
    实验设置
    """
    parser.add_argument('--experiment-type', type = str, default = 'attack_zero', choices = ['attack_zero', 'attack_one', 'attack_two', 'attack_three',\
                                                                                             'attack_one_slaps', 'attack_two_slaps', 'attack_three_slaps',\
                                                                                              'random_baseline', 'ablation_one', 'ablation_two', 'my_attack',\
                                                                                                'my_attack_slaps', 'ablation_two_slaps', 'my_attack_competitive', \
                                                                                                 'ablation_four', 'ablation_three', 'normal_query' ,'my_attack_competitive_ablation_one'])
    parser.add_argument("--query-budget", type = int, default=200)
    parser.add_argument("--attack-seed", type = int, default=42)
    parser.add_argument('--gpu', type=int, default=0,help="GPU device ID. Use -1 for CPU training")
    parser.add_argument('--transductive', action = 'store_true')
    parser.add_argument('--surrogate-path', type = str, default = 'surrogate_model')
    parser.add_argument('--save-query', action = 'store_true')
    parser.add_argument('--query-save-path', type = str, default = 'query_graph')
    parser.add_argument('--neg-model', action = 'store_true')
    parser.add_argument('--negative-path', type = str, default='negative_model')
    parser.add_argument('--log-type', type = str, default='attack_log')
    parser.add_argument('--num-epochs', type=int, default=200)
    parser.add_argument("--log-detail", action='store_true')
    parser.add_argument("--save-model", action='store_true')
    parser.add_argument("--wm-target", action='store_true')

    """
    数据集设置
    """
    parser.add_argument('--dataset', type = str, default='cora', choices = ['cora', 'citeseer', 'pubmed', 'ogbn-arxiv'])
    parser.add_argument('--train-size', type = float, default=0.5)
    parser.add_argument('--test-size', type = float, default=0.2)
    parser.add_argument('--val-size', type = float, default=0.3)
    
    """
    替代模型设置
    """
    parser.add_argument('--surrogate-model', type = str, default = 'MPNN')
    parser.add_argument('--surrogate-gnn', type = str, default = 'gcn', choices = ['gcn', 'sage', 'gat'])
    parser.add_argument("--surrogate-hidden-size", type = int, default=128)
    parser.add_argument("--surrogate-num-layers", type = int, default=3)
    parser.add_argument("--dropout", type = float, default=0.5)
    parser.add_argument('--in-dropout', type = float, default=0.15, help = "dropout for input layer")
    parser.add_argument('--num-heads', type=int, default=1,
                        help='number of heads for attention')
    parser.add_argument('--pre-ln', action='store_true')
    parser.add_argument('--bn', action='store_true', help='use normalization for GNNs')
    parser.add_argument('--res', action='store_true', help='use residual connections for GNNs')
    parser.add_argument('--ln', action='store_true', help='use normalization for GNNs')
    parser.add_argument('--jk', action='store_true', help='use JK for GNNs')
    parser.add_argument("--gnn", type = str, default='gcn', choices = ['gcn', 'sage', 'gat'])
    parser.add_argument('--attn_drop', type=float, default=0.5)
    parser.add_argument('--use_attn_drop', action='store_true', help ="attention dropout for GAT")
    parser.add_argument("--surrogate-lr", type = float, default=0.0005)
    parser.add_argument("--s-step", type=int, default=10, help="The number of training iterations per epoch for the surrogate model")
    # parser.add_argument('--pre-linear', action='store_true')

    """
    生成模型设置
    """
    parser.add_argument('--nz', type=int, default=32)
    parser.add_argument('--generator-dropout',type=float, default=0.5)
    parser.add_argument("--batch-size", type=int, default=500)
    parser.add_argument("--g-step", type=int, default=5, help="The number of training iterations per epoch for the generator")

    """
    图结构生成设置
    """
    parser.add_argument('--connection', type = str, default = 'knn', choices = ['knn', 'onlynodes', 'similarity'])
    parser.add_argument('--thresholds', type = float, default = 0.95)
    parser.add_argument('--k', type = int, default = 3, help = "k of knn edge generation.")
    parser.add_argument('--knn-metrics', type = str, default = 'cosine')
    parser.add_argument("--generator-lr", type = float, default=1e-6)

    """
    slaps设置
    """
    parser.add_argument("--use-slaps", action = 'store_true')
    parser.add_argument('--slaps-layers', type=int, default=2)
    parser.add_argument('--slaps-knn-metrics', type = str, default = 'cosine')
    parser.add_argument('--slaps-k', type = int, default = 7, help = "k of knn edge generation.")
    parser.add_argument('--slaps-elu-i', type=int, default=6)
    parser.add_argument('--slaps-mlp-act', type=str, default='relu', choices=["relu", "tanh"])
    parser.add_argument("--slaps-dropout", type = float, default=0.5)
    parser.add_argument('--slaps-dropout-adj', type=float, default=0.5)
    parser.add_argument("--slaps-adj-lr", type = float, default=0.01)
    parser.add_argument("--slaps-iters", type = int, default=20)
    parser.add_argument("--sparse", action='store_true')
    parser.add_argument("--pos-mask-ratio", type = int, default=20)
    parser.add_argument("--neg-mask-ratio", type = int, default=5)

    """
    contrastive设置
    """
    parser.add_argument("--use-contrastive", action = 'store_true')
    parser.add_argument('--contrastive-layers', type=int, default=2)
    parser.add_argument('--contrastive-k', type = int, default = 7, help = "k of knn edge generation.")
    parser.add_argument('--contrastive-elu-i', type=int, default=6)
    parser.add_argument('--contrastive-act', type=str, default='relu', choices=["relu", "tanh"])
    parser.add_argument('--contrastive-dropout', type=float, default=0.5)
    parser.add_argument('--contrastive-dropout-adj', type=float, default=0.5)
    parser.add_argument("--contrastive-generator-lr", type = float, default=0.0001)
    parser.add_argument("--contrastive-encoder-lr", type = float, default=0.0001)
    parser.add_argument('--maskfeat_rate', type=float, default=0.2)
    parser.add_argument("--contrastive-iters", type = int, default=20)
    parser.add_argument('--anchor-update', type=int, default=1, choices = [0, 1])
    parser.add_argument('--anchor-update-step', type=int, default=5)
    parser.add_argument('--alpha', type = float, default = 0.5)
    parser.add_argument('--replay-every', type = int, default = 10)
    
    """
    目标模型设置
    """
    parser.add_argument('--target-path', type = str, default='target_model')
    parser.add_argument("--target-model", type = str, default='MPNN', choices=['GraphMLP', 'MPNN', 'Polynormer', 'Sgformer', 'GraphGPS'])
    parser.add_argument("--target-gnn", type = str, default='gcn', choices = ['gcn', 'sage', 'gat'])
    parser.add_argument("--target-hidden-size", type = int, default=512)
    parser.add_argument("--target-num-layers", type = int, default=3)
    parser.add_argument('--target-seed', type = int, default=42)

    """
    Attack zero设置
    """
    parser.add_argument('--query-ratio', type = float, default = 1)

    """
    Attack one设置
    """
    parser.add_argument("--epsilon", type = float, default=1e-6)
    parser.add_argument("--num-directions", type = int, default=2)
    
    """
    应用防御时的参数设置
    """
    parser.add_argument("--defense-on", action = 'store_true')
    parser.add_argument("--defense-method", type=str, default='my_detection', choices = ['my_detection', 'fdinet', 'seat', 'prada'])
    parser.add_argument("--detector-path", type=str, default="defense_model")
    
    """
    My_detection防御设置
    """
    parser.add_argument("--max-sequence-length", type = int, default=8)
    parser.add_argument('--use-residual', action="store_true")
    parser.add_argument('--use-mapping', action="store_true")
    parser.add_argument('--add-noise', action="store_true")
    parser.add_argument("--defense-noise-ratio", type = float, default = 0.4)
    parser.add_argument("--encode-option", type = int, choices=[0,1,2], default=2)
    parser.add_argument("--defense-bins", type = int, default = 10)
    parser.add_argument('--classification', action="store_true")

    """
    Seat设置
    """
    parser.add_argument('--score-threshold', type=float, default=0.5)
    parser.add_argument('--seat-delta', type=float, default=1)

    """
    Fdinet设置
    """
    parser.add_argument('--fdinet-threshold', type=float, default=0.45)
    parser.add_argument('--fdinet-sample-ratio', type=float, default=0.5)

    """
    prada设置
    """
    parser.add_argument('--shapiro-threshold', type=float, default=0.95)
    parser.add_argument('--prada-sample-ratio', type=float, default=0.1)
    parser.add_argument('--detect-frequency', type = int, default=1)
    parser.add_argument('--std-m', type = int, default=3)
    parser.add_argument('--prada-threshold-length', type = int, default=100)
    parser.add_argument('--prada-sub-length', type = int, default=10)

    if not defense_use:
        args = parser.parse_args()
    else:
        args = parser.parse_known_args()
    return args

def get_active_defense_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--defense-method", type=str, default='my_detection', choices = ['my_detection', 'fdinet', 'seat', 'prada'])
    parser.add_argument("--defense-seed", type=int, default=42)
    parser.add_argument("--defense-model-path", type=str, default="defense_model")
    parser.add_argument("--defense-data-path", type=str, default="defense_data")
    parser.add_argument('--log-type', type = str, default='active_defense_log')
    parser.add_argument('--query-save-path', type = str, default = 'query_graph')
    parser.add_argument('--transductive', action = 'store_true')
    parser.add_argument('--log-detail', action = 'store_true')
    parser.add_argument('--evaluation', action = 'store_true')
    parser.add_argument("--classification", action = 'store_true')
    parser.add_argument('--gpu', type=int, default=0,help="GPU device ID. Use -1 for CPU training")

    """
    数据集设置
    """
    parser.add_argument('--dataset', type = str, default='cora', choices = ['cora', 'citeseer', 'pubmed'])
    parser.add_argument('--train-size', type = float, default=0.5)
    parser.add_argument('--test-size', type = float, default=0.2)
    parser.add_argument('--val-size', type = float, default=0.3)

    """
    目标模型设置
    """
    parser.add_argument('--target-path', type = str, default='target_model')
    parser.add_argument("--target-model", type = str, default='MPNN', choices=['GraphMLP', 'MPNN', 'Polynormer', 'Sgformer', 'GraphGPS'])
    parser.add_argument("--target-gnn", type = str, default='gcn', choices = ['gcn', 'sage', 'gat'])
    parser.add_argument("--target-hidden-size", type = int, default=512)
    parser.add_argument("--target-num-layers", type = int, default=3)
    parser.add_argument('--target-seed', type = int, default=42)

    """
    my_detection检测序列设置
    """
    parser.add_argument("--defense-seq-length", type=int, default=8)
    parser.add_argument('--defense-model', type = str, choices = ['gru', 'rnn', 'lstm', 'mlp'], default = 'gru')
    parser.add_argument('--defense-type', type = str, choices = ['classification', 'reinforcement'], default = 'reinforcement')
    parser.add_argument('--defense', action="store_true")
    parser.add_argument("--defense-bins", type = int, default = 10)
    parser.add_argument('--use-residual', action="store_true")
    parser.add_argument('--use-mapping', action="store_true")
    parser.add_argument('--add-noise', action="store_true")
    parser.add_argument("--defense-noise-ratio", type = float, default = 0.4)

    parser.add_argument("--encode-option", type = int, choices=[0,1,2], default=2)
    parser.add_argument("--load-data", action="store_true")
    parser.add_argument('--attack-type', type = str, default='my_attack')
    parser.add_argument("--feature-random", action = 'store_true')
    parser.add_argument('--nz', type=int, default=32)
    parser.add_argument('--generator-dropout',type=float, default=0.5)
    parser.add_argument('--defense-batch-size', type=int, default=16)
    parser.add_argument('--connection', type = str, default = 'knn', choices = ['knn', 'onlynodes', 'similarity'])
    parser.add_argument('--thresholds', type = float, default = 0.9)
    parser.add_argument('--k', type = int, default = 3, help = "k of knn edge generation.")
    parser.add_argument('--knn-metrics', type = str, default = 'cosine')
    parser.add_argument("--defense-original-size", type = int, default = 400)
    parser.add_argument("--defense-sample-size", type=int, default=64)
    parser.add_argument("--defense-positive-size", type=int, default=300)
    parser.add_argument("--defense-negative-clean-size", type=int, default=200)
    parser.add_argument("--defense-negative-random-size", type=int, default=100)
    parser.add_argument("--max-sequence-length", type = int, default=8)
    parser.add_argument("--defense-max-seq-length", type=int, default=12)
    parser.add_argument("--defense-min-seq-length", type=int, default=6)
    parser.add_argument('--defense-test-size', type=float, default=0.4)
    parser.add_argument('--defense-hidden-size', type=int, default=512, choices = [64, 128, 196, 256, 512])
    parser.add_argument('--defense-hidden-action-size', type=int, default=64, choices = [8, 16, 32, 24, 64, 48, 128])
    
    parser.add_argument("--defense-mlp-hidden-dim1", type=int, default=128)
    parser.add_argument("--defense-mlp-hidden-dim2", type=int, default=64)
    parser.add_argument("--defense-mlp-lr", type=float, default=3e-4)
    parser.add_argument('--defense-action-dim', type=int, default=2)
    parser.add_argument('--defense-lr', type=float, default=1e-5, choices = [5e-5, 1e-5, 5e-4, 1e-4, 5e-3, 1e-3])
    parser.add_argument('--defense-K-epochs', type=int, default=10)
    parser.add_argument('--defense-clip-epsilon', type=float, default=0.1, choices = [0.1, 0.2, 0.3, 0.4])
    parser.add_argument('--defense-entropy-coef', type=float, default=0.01, choices = [0.01, 0.02, 0.03, 0.1])
    parser.add_argument('--defense-num-epochs', type=int, default=50)
    parser.add_argument('--defense-gamma',type=float,default=0.99)
    parser.add_argument('--defense-lam', type=float, default=0.95, choices = [0.95, 0.85])

    """
    prada设置
    """
    parser.add_argument('--shapiro-threshold', type=float, default=0.9)
    parser.add_argument('--prada-sample-ratio', type=float, default=0.1)
    parser.add_argument('--detect-frequency', type = int, default=1)
    parser.add_argument('--std-m', type = int, default=3)
    parser.add_argument('--prada-threshold-length', type = int, default=100)
    parser.add_argument('--prada-sub-length', type = int, default=10)

    """
    seat设置
    """
    parser.add_argument('--score-threshold', type=float, default=0.5)
    parser.add_argument('--seat-delta', type=float, default=1)
    parser.add_argument('--seat-epochs', type=float, default=50)
    parser.add_argument('--encoder-lr', type=float, default=1e-3)
    parser.add_argument('--encoder-wd', type=float, default=5e-4)
    parser.add_argument('--encoder-hidden', type=int, default=256)
    parser.add_argument('--encoder-layers', type=int, default=2)
    parser.add_argument('--encoder-dropout', type=float, default=0.4)
    parser.add_argument('--graph-count', type = int, default=20)
    parser.add_argument('--seat-mask-rate', type=float, default=0.3)
    parser.add_argument('--seat-train-ratio', type=float, default=0.6)

    """
    fdinet configurations
    """
    parser.add_argument('--fdinet-mask-rate', type=float, default=0.3)
    parser.add_argument('--fdinet-pos-sample-ratio', type=float, default=0.2)
    parser.add_argument('--fdinet-neg-sample-ratio', type=float, default=0.3)
    parser.add_argument('--fdinet-graph-count', type = int, default=20)
    parser.add_argument('--fdinet-top-k', type = int, default=20)
    parser.add_argument('--fdinet-test-size', type = float, default=0.2)
    parser.add_argument('--fdinet-hidden-size', type = int, default=128)
    parser.add_argument('--fdinet-num-layers', type = int, default=3)
    parser.add_argument('--fdinet-lr', type=float, default=1e-3)
    parser.add_argument('--fdinet-wd', type=float, default=5e-4)
    parser.add_argument('--fdinet-dropout', type=float, default=0.4)
    parser.add_argument('--fdinet-epochs', type=int, default=200)
    parser.add_argument('--fdinet-batch-size', type=int, default=16)
    parser.add_argument('--fdinet-threshold', type=float, default=0.45)
    parser.add_argument('--fdinet-sample-ratio', type=float, default=0.5)

    """
    evaluator设置
    """
    parser.add_argument('--eval-nz', type=int, default=32)
    parser.add_argument('--eval-generator-dropout',type=float, default=0.5)
    parser.add_argument('--eval-connection', type = str, default = 'knn', choices = ['knn', 'onlynodes', 'similarity'])
    parser.add_argument('--eval-thresholds', type = float, default = 0.95)
    parser.add_argument('--eval-k', type = int, default = 3, help = "k of knn edge generation.")
    parser.add_argument('--eval-knn-metrics', type = str, default = 'cosine')
    parser.add_argument("--eval-batch-size", type=int, default=500)

    parser.add_argument('--random-evaluation-size',type=int, default=300)
    parser.add_argument('--original-evaluation-size',type=int, default=300)
    parser.add_argument('--attack-evaluation-size',type=int, default=300)
    

    args = parser.parse_args()
    return args

def get_passive_defense_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--verification-generation", action = 'store_true')
    parser.add_argument("--defense-method", type=str, default='my_fingerprinting', choices = ['my_fingerprinting', 'my_fingerprinting_v2', 'watermark', 'grove', 'my_fingerprinting_baseline'])
    parser.add_argument("--defense-seed", type=int, default=42)
    parser.add_argument("--defense-model-path", type=str, default="defense_model")
    parser.add_argument("--defense-data-path", type=str, default="defense_data")
    parser.add_argument('--log-type', type = str, default='passive_defense_log')
    parser.add_argument('--gpu', type=int, default=0,help="GPU device ID. Use -1 for CPU training")
    parser.add_argument('--transductive', action = 'store_true')
    parser.add_argument('--log-detail', action = 'store_true')

    """
    数据集设置
    """
    parser.add_argument('--dataset', type = str, default='cora', choices = ['cora', 'citeseer', 'pubmed'])
    parser.add_argument('--train-size', type = float, default=0.5)
    parser.add_argument('--test-size', type = float, default=0.2)
    parser.add_argument('--val-size', type = float, default=0.3)

    """
    目标模型设置
    """
    parser.add_argument('--target-path', type = str, default='target_model')
    parser.add_argument("--target-model", type = str, default='MPNN', choices=['GraphMLP', 'MPNN', 'Polynormer', 'Sgformer', 'GraphGPS'])
    parser.add_argument("--target-gnn", type = str, default='gcn', choices = ['gcn', 'sage', 'gat'])
    parser.add_argument("--target-hidden-size", type = int, default=256)
    parser.add_argument("--target-num-layers", type = int, default=2)
    parser.add_argument('--target-seed', type = int, default=42)

    """
    正影子模型设置
    """
    parser.add_argument('--positive-path', type = str, default='positive_model')
    parser.add_argument("--positive-model", type = str, default='MPNN', choices=['GraphMLP', 'MPNN', 'Polynormer', 'Sgformer', 'GraphGPS'])
    parser.add_argument("--positive-gnn", type = str, default='gcn', choices = ['gcn', 'sage', 'gat'])
    parser.add_argument("--positive-hidden-size", type = int, default=256)
    parser.add_argument("--positive-num-layers", type = int, default=2)
    parser.add_argument("--positive-seed", type = int, default=0)
    """
    负影子模型设置
    """
    parser.add_argument('--attack-type', type = str, default='my_attack')
    parser.add_argument('--negative-path', type = str, default='negative_model')
    parser.add_argument("--negative-model", type = str, default='MPNN', choices=['GraphMLP', 'MPNN', 'Polynormer', 'Sgformer', 'GraphGPS'])
    parser.add_argument("--negative-gnn", type = str, default='gcn', choices = ['gcn', 'sage', 'gat'])
    parser.add_argument("--negative-hidden-size", type = int, default=128)
    parser.add_argument("--negative-num-layers", type = int, default=3)
    parser.add_argument("--negative-seed", type = int, default=42)

    """
    my_fingerprinting设置
    """
    parser.add_argument('--encode-option', type=int, default=2, choices = [0, 1, 2])
    parser.add_argument('--without-reinforcement', action = 'store_true')
    parser.add_argument('--repeat', type=int, default=1, help='number of runs')
    parser.add_argument('--myfinger-hidden-size', type=int, default=128, help='hidden dimension')
    parser.add_argument('--myfinger-lr', type = float, default = 1e-4)
    parser.add_argument('--node-budget', type=int, default=1, help='node budget per node')
    parser.add_argument('--edge-budget', type=int, default=5, help='edge budget')
    parser.add_argument('--my-finger-epochs', type=int, default=2, help='number of epochs to train')
    parser.add_argument('--khop-feat', type=int, default=1, help='order of subgraphs to generate node features')
    parser.add_argument('--gnn-dropout', type = float, default = 0.2)
    parser.add_argument('--linear-dropout', type = float, default = 0.2)
    parser.add_argument('--patience', type=int, default=3, help='patience for early stopping')
    parser.add_argument('--discount_factor', type=float, default=0.95, help='discount factor (default: 0.99)')
    parser.add_argument('--accumulation_step', type=int, default=1, help='step to update params')
    parser.add_argument('--my-threshold', type = float, default = 0.6)

    """
    Watermark设置
    """
    parser.add_argument('--pg', type=float, default=0.08)
    parser.add_argument('--pr', type=float, default=0.1)
    parser.add_argument('--num-wm-nodes', type=int, default=512)
    parser.add_argument('--wm_train_ratio', type=float, default=0.8)

    """
    Grove设置
    """
    parser.add_argument('--mask_node_ratio', type=float, default=1.0)
    parser.add_argument('--mask_feat_ratio', type=float, default=0.2)
    parser.add_argument('--feature_random_seed', type=int, default=999)
    parser.add_argument('--mask-method', type=str, default='flip')
    parser.add_argument("--grove-seed", type=int, default=42)

    """
    myfingerprinting_baseline设置
    """
    """
    生成模型设置
    """
    parser.add_argument('--nz', type=int, default=32)
    parser.add_argument('--generator-dropout',type=float, default=0.5)
    parser.add_argument("--batch-size", type=int, default=2000)
    parser.add_argument("--g-step", type=int, default=5, help="The number of training iterations per epoch for the generator")

    """
    图结构生成设置
    """
    parser.add_argument('--connection', type = str, default = 'knn', choices = ['knn', 'onlynodes', 'similarity'])
    parser.add_argument('--thresholds', type = float, default = 0.95)
    parser.add_argument('--k', type = int, default = 3, help = "k of knn edge generation.")
    parser.add_argument('--knn-metrics', type = str, default = 'cosine')
    parser.add_argument("--generator-lr", type = float, default=1e-6)
    parser.add_argument("--generation-epochs", type = int, default=200)

    args = parser.parse_args()

    return args