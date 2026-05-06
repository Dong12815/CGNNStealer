from models.GraphMLP import GraphMLP
from models.mpnn import MPNN
from models.polynormer import Polynormer
from models.sgformer import SGFormer, GCN
from models.graphgps import GraphGPS

def create_target_model(args, feature_size, device):
    """
    根据参数要求创建目标模型
    """
    if args.target_model == 'MPNN':
        target_model = MPNN(feature_size, args.hidden_dim, args.n_classes, local_layers=args.num_layers,
            in_dropout=args.in_dropout, dropout=args.dropout,
            heads=args.num_heads, pre_ln=args.pre_ln,
            bn=args.bn, res=args.res, ln=args.ln, jk=args.jk, attn_drop = args.attn_drop, use_attn_drop = args.use_attn_drop, gnn = args.gnn).to(device)
    elif args.target_model == 'Polynormer':
        target_model = Polynormer(feature_size, args.hidden_dim, args.n_classes, local_layers=args.num_layers, global_layers=args.global_layers,
            in_dropout=args.in_dropout, dropout=args.dropout, global_dropout=args.global_dropout,
            heads=args.num_heads, beta=args.beta, pre_ln=args.pre_ln).to(device)
    elif args.target_model == 'Sgformer':
        gnn = GCN(in_channels=feature_size,
                    hidden_channels=args.hidden_dim,
                    out_channels=args.hidden_dim,
                    num_layers=args.num_layers,
                    dropout=args.dropout)
        target_model = SGFormer(feature_size, args.hidden_dim, args.n_classes, num_layers=args.num_layers, alpha=args.alpha, dropout=args.dropout, 
                        num_heads=args.num_heads, use_bn=args.bn, use_residual=args.res, 
                        use_graph=args.use_graph, use_weight=args.use_weight, use_act=args.use_act, 
                        graph_weight=args.graph_weight, gnn=gnn, aggregate=args.aggregate, jk=args.jk).to(device)
    elif args.target_model == 'GraphGPS':
        target_model = GraphGPS(feature_size, args.n_classes, args.hidden_dim, args.num_layers, args.gnn, args.num_heads, args.dropout).to(device)
    else:
        target_model = GraphMLP(feature_size, args.hidden_dim, args.n_classes, args.num_layers, args.dropout)
    return target_model