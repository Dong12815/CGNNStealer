import torch as th
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from utils.early_stop import EarlyStopper
from utils.dataset import GraphGallery, ObgnArxiv
from utils.target_util import create_target_model
import argparse
import os
import time
import pickle
import logging
from datetime import datetime
from utils.util import setup_seed

"""
传递训练参数
"""
def parse_args():
    parser = argparse.ArgumentParser()
    
    """
    experiment configurations
    """
    parser.add_argument('--gpu', type=int, default=0,
                       help="GPU device ID. Use -1 for CPU training")
    parser.add_argument('--num-workers', type = int, default=0)
    parser.add_argument('--transductive', action = 'store_true')
    parser.add_argument('--dataset', type = str, default='pubmed', choices = ['pubmed', 'cora', 'citeseer', 'amazon_cs', 'ogbn-arxiv'])
    # parser.add_argument('--shadow-model', action = 'store_true')
    parser.add_argument('--local_attn', action='store_true')
    parser.add_argument('--gnn', type = str, default='gcn', choices = ['gcn', 'sage', 'gat'])
    parser.add_argument('--runs', type = int, default=1)
    parser.add_argument('--target-path', type = str, default='target_model')
    parser.add_argument('--positive-path', type = str, default='positive_model')
    parser.add_argument('--pos-model', action = 'store_true')
    parser.add_argument('--train-size', type = float, default=0.5)
    parser.add_argument('--test-size', type = float, default=0.2)
    parser.add_argument('--val-size', type = float, default=0.3)
    parser.add_argument('--target-seed', type = int, default=42)

    """
    target model configurations
    """
    parser.add_argument('--target-model', type = str, choices = ['GraphMLP', 'MPNN', 'Polynormer', 'Sgformer', 'GraphGPS'], default='MPNN')
    parser.add_argument('--num-layers', type = int, default=3, help = "7 for ogbn-arxiv")
    parser.add_argument('--hidden-dim', type = int, default=128, help="512 for ogbn-arxiv")
    parser.add_argument('--in-dropout', type = float, default=0.15, help = "dropout for input layer")
    parser.add_argument('--dropout', type = float, default=0.5)
    parser.add_argument('--lr', type = float, default=0.001)
    parser.add_argument('--wd', type = float, default=5e-4)
    parser.add_argument('--num-epochs', type = int, default=200)
    parser.add_argument('--batch_size', type = int, default=512)
    parser.add_argument('--num-heads',type=int, default=1)
    parser.add_argument('--fan-out',type=str, default='10,10,10')
    # parser.add_argument('--early-stop', action = 'store_true')
    parser.add_argument('--pre_ln', action='store_true')
    parser.add_argument('--res', action='store_true', help='use residual connections for GNNs')
    parser.add_argument('--ln', action='store_true', help='use normalization for GNNs')
    parser.add_argument('--bn', action='store_true', help='use normalization for GNNs')
    parser.add_argument('--jk', action='store_true', help='use JK for GNNs')
    parser.add_argument('--attn_drop', type=float, default=0.5)
    parser.add_argument('--use_attn_drop', action='store_true', help ="attention dropout for GAT")

    """
    polynormer configurations
    """
    parser.add_argument('--global_layers', type=int, default=2,
                        help='number of layers for global attention')
    parser.add_argument('--beta', type=float, default=-1.0,
                        help='Polynormer beta initialization')
    parser.add_argument('--global_dropout', type=float, default=None)

    """
    sgformer configurations
    """
    parser.add_argument('--alpha', type=float, default=0.5,
                        help='weight for residual link')
    parser.add_argument('--use-graph', action='store_true', help='use pos emb')
    parser.add_argument('--use-weight', action='store_true')
    parser.add_argument('--attention', type=str, default='gcn')
    parser.add_argument('--graph-weight', type=float,
                        default=0.8, help='graph weight.')
    parser.add_argument('--use-act', action='store_true', help='use activation for each trans layer')
    parser.add_argument('--aggregate', type=str, default='add',
                        help='aggregate type, add or cat.')
    return parser.parse_args()

def evaluate_transductive_model(model, g, idx, loss_fcn, return_loss = False):
    """
    评估Transductive Model
    """
    model.eval()
    out, _ = model(g, g.ndata['features'])
    y_true = g.ndata['labels'][idx]
    y_pred = th.argmax(out[idx].detach(), dim = 1)

    acc =  (y_true == y_pred).sum() / y_pred.shape[0]
    loss = 0.0
    if return_loss:
        out = F.log_softmax(out, dim=1)
        loss = loss_fcn(out[idx], g.ndata['labels'][idx].long())
    return acc, loss

def evaluate_inductive_model(model, val_g, loss_fcn, return_loss = False):
    """
    评估Inductive Model
    """
    model.eval()
    out, _ = model(val_g, val_g.ndata['features'])
    y_true = val_g.ndata['labels']
    y_pred = th.argmax(out.detach(), dim = 1)

    acc =  (y_true == y_pred).sum() / y_pred.shape[0]
    loss = 0.0
    if return_loss:
        out = F.log_softmax(out, dim=1)
        loss = loss_fcn(out, val_g.ndata['labels'].long())
    return acc, loss

def train_transductive_target(target_model, g, train_idx, val_idx, loss_fcn, optimizer, save_path, save_name, num_epochs, scheduler = None):
    """
    训练Transductive Model
    """
    best_val = float('-inf')
    for epoch in range(num_epochs):
        target_model.train()
        tic = time.time()
        optimizer.zero_grad()

        out, _ = target_model(g, g.ndata['features'])
        out = F.log_softmax(out, dim=1)
        loss = loss_fcn(out[train_idx], g.ndata['labels'][train_idx].long())
        loss.backward()
        optimizer.step()

        train_acc = (th.argmax(out[train_idx], dim = 1) == g.ndata['labels'][train_idx]).sum().item() / train_idx.shape[0]
        train_loss = loss.item() 
        toc = time.time()

        val_acc, val_loss = evaluate_transductive_model(target_model, g, val_idx, loss_fcn, return_loss = True)
        if val_acc > best_val:
            best_val = val_acc
            th.save(target_model, save_path + save_name)
            # pickle.dump(args, open(save_path + 'target_model_%s_model_args'%(args.dataset), 'wb'))

        logging.info('Epoch {} Time(s): {:.4f}, Train Acc:{:.4f}, Train Loss:{:.4f}, Val_Acc:{:.4f}, Val Loss:{:.4f}'.format(epoch, toc - tic, train_acc, train_loss, val_acc, val_loss))


def train_inductive_target(target_model, train_g, val_g, loss_fcn, optimizer, save_path, save_name, num_epochs):
    """
    训练Inductive Model
    """
    best_val = float('-inf')
    for epoch in range(num_epochs):
        target_model.train()
        tic = time.time()
        optimizer.zero_grad()

        out, _ = target_model(train_g, train_g.ndata['features'])
        out = F.log_softmax(out, dim=1)
        loss = loss_fcn(out, train_g.ndata['labels'])
        loss.backward()
        optimizer.step()
        train_acc = (th.argmax(out, dim = 1) == train_g.ndata['labels'].long()).sum().item() / train_g.ndata['features'].shape[0]
        train_loss = loss.item() 
        toc = time.time()

        val_acc, val_loss = evaluate_inductive_model(target_model, val_g, loss_fcn, return_loss = True)
        if val_acc > best_val:
            best_val = val_acc
            th.save(target_model, save_path + save_name)
            # pickle.dump(args, open(save_path + 'target_model_%s_model_args'%(dataset), 'wb'))

        logging.info('Epoch {} Time(s): {:.4f}, Train Acc:{:.4f}, Train Loss:{:.4f}, Val_Acc:{:.4f}, Val Loss:{:.4f}'.format(epoch, toc - tic, train_acc, train_loss, val_acc, val_loss))

if __name__ == '__main__':
    """
    训练目标模型
    """
    args = parse_args()
    
    setup_seed(args.target_seed)

    if th.cuda.is_available():
        device = th.device('cuda:%d' % args.gpu)
    else:
        device = th.device('cpu')
    
    """
    加载数据集
    """
    if args.dataset == "ogbn-arxiv":
        data_processor = ObgnArxiv(args.transductive)
        g = data_processor.g
        args.feature_size = data_processor.feature_size
        args.n_classes = data_processor.n_classes
    else:
        DATA_PATH = 'data_split/{}'.format(args.dataset)
        data_processor = GraphGallery(args.dataset, DATA_PATH, device, args.transductive, frac_list = [args.train_size, args.test_size, args.val_size], shadow_model = args.pos_model)
        g = data_processor.g
        args.feature_size = data_processor.feature_size
        args.n_classes = data_processor.n_classes   

    """
    确定训练方式
    """
    if args.transductive:
        train_type = 'transductive'
    else:
        train_type = 'inductive'

    """
    判断训练目标模型还是正影子模型
    """
    if args.pos_model:
        SAVE_PATH = '%s/%s/%s_%s_%s/%s/%s_%s_%s_%s_%s/' % (args.positive_path, args.dataset,int(args.train_size*10), int(args.test_size*10), int(args.val_size*10), train_type, args.target_model, args.gnn, args.num_layers, args.hidden_dim, args.target_seed)
    else:
        SAVE_PATH = '%s/%s/%s_%s_%s/%s/%s_%s_%s_%s_%s/' % (args.target_path, args.dataset,int(args.train_size*10), int(args.test_size*10), int(args.val_size*10), train_type, args.target_model, args.gnn, args.num_layers, args.hidden_dim, args.target_seed)
    
    os.makedirs(SAVE_PATH, exist_ok=True)

    """
    创建日志文件
    """
    logging.basicConfig(
        level=logging.INFO,
        format='%(message)s',
        handlers=[
            logging.FileHandler(f"{SAVE_PATH}/{datetime.now().strftime('%Y_%m_%d_%H_%M_%S')}.log"),
            logging.StreamHandler()
        ]
    )

    logging.info(str(args))

    g = g.to(device)

    """
    创建目标模型：
    （1）MPNN（GCN,GraphSAGE,GAT）
    （2）Graph Transformer（Polynormer, Sgformer, GraphGPS）
    """
    target_model = create_target_model(args, data_processor.feature_size, device)

    """
    损失函数为NLLLoss
    """
    loss_fcn = nn.NLLLoss()
    optimizer = optim.Adam(target_model.parameters(), weight_decay = args.wd, lr=args.lr)

    """
    获得训练，测试，验证集节点在原图中的位置
    """
    train_idx = data_processor.get_train_idx()
    test_idx = data_processor.get_test_idx()
    val_idx = data_processor.get_valid_idx()

    num_train = len(train_idx)
    num_test = len(test_idx)
    num_val = len(val_idx)
    
    """
    训练args.runs（默认为1）轮次，保存每一轮次的训练结果模型
    """
    for i in range(args.runs):
        SAVE_NAME = 'positive_model' if args.pos_model else 'target_model'
        if args.transductive:
            """
            以Transductive模式训练目标模型
            """
            train_transductive_target(target_model, g, train_idx, val_idx, loss_fcn, optimizer, SAVE_PATH, SAVE_NAME, args.num_epochs)
            target_model = th.load(SAVE_PATH+SAVE_NAME)
            test_acc, _ = evaluate_transductive_model(target_model, g, test_idx, loss_fcn)
            logging.info('Run {}, Test Acc:{:.4f}'.format(i, test_acc))
        else:
            """
            以Inductive模式训练目标模型
            """
            train_g = data_processor.get_train()
            train_g = train_g.to(device)
            test_g = data_processor.get_test()
            test_g = test_g.to(device)
            val_g = data_processor.get_val()
            val_g = val_g.to(device)
            train_inductive_target(target_model, train_g, val_g, loss_fcn, optimizer, SAVE_PATH, SAVE_NAME, args.num_epochs)
            target_model = th.load(SAVE_PATH+SAVE_NAME)
            test_acc, _ = evaluate_inductive_model(target_model, test_g, loss_fcn)
            logging.info('Run {}, Test Acc:{:.4f}'.format(i, test_acc))
    
    """
    保存目标模型参数
    """
    pickle.dump(args, open(SAVE_PATH + 'model_args', 'wb'))
    print("Finish")
