import argparse
import pickle
from torch.nn.utils.rnn import pad_sequence
from defense_models.gru import *
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    accuracy_score
)
import warnings
import torch.optim as optim
import torch as th
from sklearn.model_selection import train_test_split
from utils.defense_util import MyDetectionDataset, SequencesDataset, collate_fn_no_pad, RLMemory, custom_reward_function, compute_returns_and_advantages
from defense_models.ppo import PPOAgent
from defense_models.mlp import StateTransformMLP
from defense_models.rnn import StandardRNN
from defense_models.lstm import StandardLSTM
from defense_models.mlp import SimpleMLP
from utils.defense_util import setup_seed
import logging
from torch.utils.data import DataLoader
import os

warnings.filterwarnings('ignore')
os.environ["OMP_NUM_THREADS"] = '2'

class MyDetectionTrainer(object):
    """
    初始化
    加载模型
    推理
    """
    def __init__(self, args, g, device):
        self.device = device
        self.train_initialization(args, g)

    def train_initialization(self, args, g):
        """
        初始化模型训练器
        g：目标模型训练图
        negative_idx：目标模型可用于训练防御模型的idx
        """
        """
        基本信息
        """
        self.load_data = args.load_data
        self.feature_size = args.feature_size
        self.n_classes = args.n_classes
        self.unique_labels = args.unique_labels

        self.g = g
        self.negative_idx = self.g.nodes()
        self.defense_test_size = args.defense_test_size
        self.model_type = args.model_type

        """
        加载目标模型
        """
        target_path = '%s/%s/%s_%s_%s/%s/%s_%s_%s_%s_%s' % (args.target_path, args.dataset,int(args.train_size*10), int(args.test_size*10), int(args.val_size*10),\
            args.model_type, args.target_model, args.target_gnn, args.target_num_layers, args.target_hidden_size, args.target_seed)
        target_name = "target_model"
        self.target_model = th.load('{}/{}'.format(target_path, target_name), map_location=th.device('cpu'))
        self.target_model = self.target_model.to(self.device)
        self.target_args = pickle.load(open('{}/{}'.format(target_path, "model_args"), 'rb'))
        
        """
        防御参数
        """
        self.use_residual = args.use_residual
        self.use_mapping = args.use_mapping
        self.add_noise = args.add_noise
        self.defense_noise_ratio = args.defense_noise_ratio
        self.classification = args.classification

        self.residual = 'residual_on' if self.use_residual else 'residual_off'
        self.mapping = 'mapping_on' if self.use_mapping else 'mapping_off'
        self.noise = f'noise_{int(self.defense_noise_ratio * 10)}' if self.add_noise else 'noise_zero'
        self.defense_hidden_action_size = args.defense_hidden_action_size
        
        self.defense_mlp_lr = args.defense_mlp_lr
        self.defense_lr = args.defense_lr
        self.defense_batch_size = args.defense_batch_size
        self.defense_K_epochs = args.defense_K_epochs
        self.defense_hidden_size = args.defense_hidden_size
        self.defense_clip_epsilon = args.defense_clip_epsilon
        self.defense_entropy_coef = args.defense_entropy_coef
        self.defense_action_dim = args.defense_action_dim
        self.defense_num_epochs = args.defense_num_epochs
        self.encode_option = args.encode_option
        print(self.encode_option)
        self.defense_gamma = args.defense_gamma
        self.defense_lam = args.defense_lam

        if args.encode_option == 0:
            self.input_size = self.n_classes * args.target_hidden_size
        elif args.encode_option == 1:
            self.input_size = self.n_classes * (args.defense_bins + 1)
        else:
            self.input_size = self.n_classes * (args.target_hidden_size + args.defense_bins + 1)

        """
        路径配置(模型路径)
        """
        if self.classification:
            self.save_path = args.model_save_path + '%s_%s_%s_%s_classification'%(self.residual, self.mapping, self.noise, args.encode_option)
        else:
            self.save_path = args.model_save_path + '%s_%s_%s_%s'%(self.residual, self.mapping, self.noise, args.encode_option)
        os.makedirs(self.save_path, exist_ok=True)

        """
        防御数据保存路径（两种实验设置：一种是随机选择节点，一种是中选择靠近中心的若干节点）
        """
        feature_random_option = "feture_random_on" if args.feature_random else "feature_random_off"
        self.defense_data_path = args.data_save_path + '/' + feature_random_option
        os.makedirs(self.defense_data_path, exist_ok=True)

        """
        保存模型参数
        """
        pickle.dump(args, open(self.save_path  + '/defense_args', 'wb'))

        """
        创建defense model
        """
        self.create_defense_model(args) 
        """
        生成embeddings
        """
        self.embedding_generation(args) 

    """
    生成嵌入表示
    """
    def embedding_generation(self, args):
        if self.load_data:
            """
            从本地加载数据
            """
            with open(self.defense_data_path+'/embs_%s.pkl'%(self.encode_option), 'rb') as f1:
                self.total_embs = pickle.load(f1)
            with open(self.defense_data_path+'/sequences_%s.pkl'%(self.encode_option), 'rb') as f2:
                self.sequences = pickle.load(f2)
            with open(self.defense_data_path+'/labels_%s.pkl'%(self.encode_option), 'rb') as f3:
                self.labels = pickle.load(f3)

            X_train, X_test, y_train, y_test = train_test_split(
                self.sequences, self.labels, test_size=self.defense_test_size, random_state=42, stratify=self.labels
            )
            
            """
            创建数据集和dataloader
            """
            train_dataset = SequencesDataset(X_train, y_train)
            test_dataset = SequencesDataset(X_test, y_test)

            self.train_loader = DataLoader(
                    train_dataset,
                    batch_size=args.defense_batch_size,
                    shuffle=True,
                    collate_fn = collate_fn_no_pad,
                    drop_last=True
                )
            self.test_loader = DataLoader(
                test_dataset,
                batch_size = args.defense_batch_size,
                shuffle=False,
                collate_fn = collate_fn_no_pad,
                drop_last=True
            )
        else:
            data_processor = MyDetectionDataset(args, self.target_model, self.device)
            """
            编码图数据
            """
            data_processor.load_synthetic_data('my_attack')
            data_processor.load_synthetic_data('random_baseline')
            data_processor.load_original_data(self.g, self.negative_idx)

            """
            创建数据集和dataloader
            """
            self.total_embs, self.sequences, self.labels = data_processor.create_dataset()
            self.train_loader, self.test_loader = data_processor.create_data_loader(test_size=args.defense_test_size)
            
            """
            将处理后的序列保存到本地
            """
            with open(self.defense_data_path+'/embs_%s.pkl'%(self.encode_option), 'wb') as f1:
                pickle.dump(self.total_embs, f1)
            with open(self.defense_data_path+'/sequences_%s.pkl'%(self.encode_option), 'wb') as f2:
                pickle.dump(self.sequences, f2)
            with open(self.defense_data_path+'/labels_%s.pkl'%(self.encode_option), 'wb') as f3:
                pickle.dump(self.labels, f3)

    def create_defense_model(self, args):
        """
        创建防御模型
        """
        if args.defense_model == 'gru':
            if self.classification:
                self.defense_model = StandardGRU(input_size=self.input_size,hidden_size=args.defense_hidden_size).to(self.device)
                self.optimizer = optim.Adam(self.defense_model.parameters(), lr=self.defense_lr)
            else:
                self.defense_model = GRU(input_size=self.input_size,\
                hidden_size=args.defense_hidden_size, action_size = 2, use_residual=args.use_residual).to(self.device)
        elif args.defense_model == 'rnn':
            self.defense_model = StandardRNN(input_size=self.input_size, hidden_size=args.defense_hidden_size).to(self.device)
        elif args.defense_model == 'lstm':
            self.defense_model = StandardLSTM(input_size=self.input_size, hidden_size=args.defense_hidden_size).to(self.device)
        elif args.defense_model == 'mlp':
            self.defense_model = SimpleMLP(input_size = self.input_size, hidden_size1 = args.defense_hidden_size, hidden_size2 = args.defense_hidden_size).to(self.device)

        self.transform_mlp = StateTransformMLP(self.defense_action_dim, self.defense_hidden_action_size, self.defense_hidden_size).to(self.device)

    def train_detection_model(self):
        """
        确定防御模型已完成初始化
        """
        assert self.defense_model is not None

        """
        创建PPO Agent
        """
        self.agent = PPOAgent(
            learning_rate=self.defense_lr,
            batch_size=self.defense_batch_size,
            K_epochs=self.defense_K_epochs,
            state_dim=self.defense_hidden_size,
            action_dim=self.defense_action_dim,
            gru=self.defense_model,
            mlp=self.transform_mlp,
            clip_epsilon=self.defense_clip_epsilon,
            entropy_coef=self.defense_entropy_coef,
            device=self.device
        ).to(self.device)

        self.memory = RLMemory()

        best_val_reward = float('-inf')
        best_f1 = -float("inf")
        best_accuracy = -float("inf")
        best_precision = -float("inf")
        best_recall = -float("inf")  

        for epoch in range(1, self.defense_num_epochs):
            if self.classification:
                self.train_classification()
            else:
                self.train_reinforcement()
            self.agent.eval()
            self.defense_model.eval()
            with th.no_grad():
                if self.classification:
                    accuracy, precision, recall, f1= self.test_classification()
                else:
                    accuracy, precision, recall, f1= self.test_reinforcement()

                logging.info("Epoch {} | Accuracy {:.5f} | Precision {:.5f} | Recall {:.5f} | F1 {:.5f}".format(epoch, accuracy, precision, recall, f1))
            
            if f1 > best_f1:
                """
                保存f1分数最高的模型
                """
                th.save(self.defense_model, self.save_path + '/defense_model')
                th.save(self.agent, self.save_path + '/ppo')
                th.save(self.transform_mlp, self.save_path + '/mlp_transform')
                best_f1 = f1
                best_accuracy = accuracy
                best_precision = precision
                best_recall = recall

        logging.info("Result | Best accuracy {:.5f} |  Best precision {:.5f} | Best recall {:.5f} | Best f1 {:.5f}".format(best_accuracy, best_precision, best_recall, best_f1))

    def train_reinforcement(self):
        """
        训练PPO Agent
        """
        episode_reward = 0.0
        self.agent.train()
        self.defense_model.train()
        self.transform_mlp.train()

        for batch_idx, (batch_seqs, batch_labels) in enumerate(self.train_loader):
            with th.no_grad():
                batch_labels = batch_labels.to(self.device)
                """
                将序列等长化，小于最大长度的序列在后面补0
                padded_seqs: 16*max_seq_len
                """
                batch_seqs = [th.tensor(seq, dtype=th.long, device=self.device) for seq in batch_seqs]
                padded_seqs = pad_sequence(batch_seqs, batch_first=True, padding_value=0)
                """
                获得有效序列的mask
                """
                mask = (padded_seqs != 0).float().to(self.device)
                max_seq_len = padded_seqs.size(1)
                
                """
                将整个batch的序列输入转为以时序为集合的输入
                all_inputs: 16*max_seq_len*input_size
                """
                all_inputs = []
                for t in range(max_seq_len):
                    node_indices = padded_seqs[:, t].tolist()
                    cur_inputs = self.total_embs[node_indices]
                    all_inputs.append(cur_inputs)
                all_inputs = th.stack(all_inputs, dim=1).to(self.device)

                """
                输入defense_model获得隐藏状态
                """
                hidden_states = self.defense_model.process_sequence(all_inputs)
                """
                hidden state维度(16, max_seq_len, hidden_size)
                """
                masked_hidden_states = hidden_states.detach() * mask.unsqueeze(-1)
                
                prob_factors = th.zeros(len(batch_seqs), max_seq_len, self.defense_action_dim, device=self.device)
                prob_factors[:, 0, :] = 1.0 / self.defense_action_dim

                all_actions, all_log_probs, all_state_values = [], [], []
                
                for t in range(max_seq_len):
                    current_hidden_state = masked_hidden_states[:, t, :]
                    
                    if self.use_mapping:
                        current_prob_factor = prob_factors[:, t, :]
                        current_custom_state = (self.transform_mlp(current_prob_factor) * current_hidden_state)
                    else:
                        current_custom_state = current_hidden_state

                    actions, log_probs, entropies, probs, state_values = self.agent.select_action(
                        current_custom_state.view(-1, self.defense_hidden_size)
                    )
                    
                    all_actions.append(actions)
                    all_log_probs.append(log_probs)
                    all_state_values.append(state_values)

                    # 为下一步准备 prob_factors
                    if self.use_mapping and t + 1 < max_seq_len:
                        prob_factors[:, t + 1, :] = probs

                actions = th.stack(all_actions, dim=1)
                log_probs = th.stack(all_log_probs, dim=1)
                state_values = th.stack(all_state_values, dim=1)
                    
                """
                计算reward
                """
                rewards = th.zeros(len(batch_seqs), max_seq_len, device=self.device)
                dones   = th.zeros(len(batch_seqs), max_seq_len, device=self.device)
                batch_predictions = actions.cpu().numpy()

                predicted_distribution = (batch_predictions == 1).mean()

                last_valid_steps = mask.sum(dim=1).long() - 1

                for i in range(len(batch_seqs)):
                    for t in range(last_valid_steps[i] + 1):
                        if mask[i, t] == 1:
                            r = custom_reward_function(
                                actions[i, t].item(),
                                batch_labels[i].item(),
                                predicted_distribution
                            )
                            rewards[i, t] = r
                            episode_reward += r
                    dones[i, last_valid_steps[i]] = 1.0

                """
                更新memory
                """
                self.memory.inputs.append(all_inputs)
                self.memory.prob_factors.append(prob_factors)
                self.memory.masks.append(mask)
                self.memory.actions.append(actions)
                self.memory.log_probs.append(log_probs)
                self.memory.rewards.append(rewards)
                self.memory.dones.append(dones)
                self.memory.state_values.append(state_values)
            
            """
            计算优势函数
            """
            compute_returns_and_advantages(self.memory, gamma=self.defense_gamma, lam=self.defense_lam)
            
            """
            更新模型参数
            """
            self.agent.update(self.memory)
            # logging.info("Epoch {} | Batch Idx {} | Batch Loss {}".format(epoch, batch_idx, batch_loss))
            """
            重置memory
            """
            self.memory.clear()


    def test_reinforcement(self):
        """
        测试强化学习模型
        """
        self.agent.eval()  
        self.defense_model.eval()
        self.transform_mlp.eval()
        """
        初始化预测结果
        """
        total_reward = 0.0
        all_true_labels = []
        all_predicted_labels = []
        all_predicted_probs = []  

        with th.no_grad():  
            for batch_seqs, batch_labels in self.test_loader:
                batch_labels = batch_labels.to(self.device)

                """
                将序列长度补齐至最大
                """
                batch_seqs = [th.tensor(seq, dtype=th.long, device=self.device) for seq in batch_seqs]
                padded_seqs = pad_sequence(batch_seqs, batch_first=True, padding_value=0)
                
                """
                获得有效序列的mask
                """
                mask = (padded_seqs != 0).float().to(self.device)

                """
                将整个batch的序列输入转为以时序为集合的输入
                all_inputs: 16*max_seq_len*input_size
                """
                max_seq_len = padded_seqs.size(1)
                hidden_states = th.zeros(len(batch_seqs), self.defense_hidden_size, device=self.device)

                all_inputs = []
                for t in range(max_seq_len):
                    node_indices = padded_seqs[:, t].tolist()
                    cur_inputs = self.total_embs[node_indices]
                    all_inputs.append(cur_inputs)
                all_inputs = th.stack(all_inputs, dim=1).to(self.device)

                """
                输入defense_model获得隐藏状态
                """
                hidden_states = self.defense_model.process_sequence(all_inputs)
                masked_hidden_states = hidden_states.detach() * mask.unsqueeze(-1)
                
                prob_factors = th.zeros(len(batch_seqs), max_seq_len, self.defense_action_dim, device=self.device)
                prob_factors[:, 0, :] = 1.0 / self.defense_action_dim

                all_actions = []
                
                for t in range(max_seq_len):
                    current_hidden_state = masked_hidden_states[:, t, :]
                    if self.use_mapping:
                        current_prob_factor = prob_factors[:, t, :]
                        current_custom_state = (self.transform_mlp(current_prob_factor) * current_hidden_state)
                    else:
                        current_custom_state = current_hidden_state

                    actions, log_probs, entropies, probs, _ = self.agent.select_action(
                        current_custom_state.view(-1, self.defense_hidden_size)
                    )
                    
                    all_actions.append(actions)

                    # 为下一步准备 prob_factors
                    if self.use_mapping and t + 1 < max_seq_len:
                        prob_factors[:, t + 1, :] = probs
                
                actions = th.stack(all_actions, dim=1)
                
                """
                获得预测动作以及对应概率
                """
                actions = actions.view(len(batch_seqs), max_seq_len) 

                for i in range(len(batch_seqs)):
                    last_valid_step = (mask[i].sum().long() - 1).item()
                    predicted_action = actions[i, last_valid_step].item()
                    # predicted_prob = log_probs[i, last_valid_step].item()  
                    true_label = batch_labels[i].item()
                    """
                    all_true_labels:真实标签
                    all_predicted_labels:预测标签
                    all_predicted_probs:预测概率
                    """
                    all_true_labels.append(true_label)
                    all_predicted_labels.append(predicted_action)
                    # all_predicted_probs.append(predicted_prob)  

        """
        计算准确率，精确率，召回率，f1分数
        """
        accuracy = accuracy_score(all_true_labels, all_predicted_labels)
        precision = precision_score(all_true_labels, all_predicted_labels, average='binary')
        recall = recall_score(all_true_labels, all_predicted_labels, average='binary')
        f1 = f1_score(all_true_labels, all_predicted_labels, average='binary')

        return accuracy, precision, recall, f1

    
    def train_classification(self):
        criterion = nn.CrossEntropyLoss()  

        best_f1 = -float("inf")
        best_accuracy = -float("inf")
        best_precision = -float("inf")
        best_recall = -float("inf")

        self.defense_model.train()
        
        total_loss = 0.0
        correct = 0
        total = 0
        for batch_idx, (batch_seqs, batch_labels) in enumerate(self.train_loader):

            batch_labels = batch_labels.to(self.device)
            batch_seqs = [th.tensor(seq, dtype=th.long, device=self.device) for seq in batch_seqs]
            padded_seqs = pad_sequence(batch_seqs, batch_first=True, padding_value=0)
            
            max_seq_len = padded_seqs.size(1)
            all_inputs = []
            
            for t in range(max_seq_len):
                node_indices = padded_seqs[:, t].tolist()
                cur_inputs = self.total_embs[node_indices]
                all_inputs.append(cur_inputs)

            
            all_inputs = th.stack(all_inputs, dim=1).to(self.device)
            logits = self.defense_model.process_sequence(all_inputs)
            loss = criterion(logits, batch_labels)

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()


    def test_classification(self):
        self.defense_model.eval()
        all_labels = []
        all_predictions = []
        all_probs = []
        with th.no_grad():
            for batch_seqs, batch_labels in self.test_loader:
                batch_labels = batch_labels.to(self.device)
                batch_seqs = [th.tensor(seq, dtype=th.long, device=self.device) for seq in batch_seqs]
                padded_seqs = pad_sequence(batch_seqs, batch_first=True, padding_value=0)

                all_inputs = []
                for t in range(padded_seqs.size(1)):
                    node_indices = padded_seqs[:, t].tolist()
                    cur_inputs = self.total_embs[node_indices]
                    all_inputs.append(cur_inputs)
                
                all_inputs = th.stack(all_inputs, dim=1).to(self.device)
                logits = self.defense_model.process_sequence(all_inputs)
                probs = th.softmax(logits, dim = 1)
                predicted = th.argmax(logits, dim = 1)

                all_labels.extend(batch_labels.cpu().tolist())
                all_predictions.extend(predicted.cpu().tolist())
                all_probs.extend(probs.cpu().tolist())

        accuracy = accuracy_score(all_labels, all_predictions)
        precision = precision_score(all_labels, all_predictions, average='binary')
        recall = recall_score(all_labels, all_predictions, average='binary')
        f1 = f1_score(all_labels, all_predictions, average='binary')
        
        return accuracy, precision, recall, f1

                
class MyDetectionDetector(object):
    def __init__(self, args, device):
        self.device = device
        self.model_type = args.model_type
        self.classification = args.classification
        self.detect_initialization(args)

    def detect_initialization(self, args):
        """
        防御参数
        """
        self.use_residual = args.use_residual
        self.use_mapping = args.use_mapping
        self.add_noise = args.add_noise
        self.defense_noise_ratio = args.defense_noise_ratio
        self.encode_option = args.encode_option
        self.max_sequence_length = args.max_sequence_length
        self.defense_bins = args.defense_bins

        self.residual = 'residual_on' if self.use_residual else 'residual_off'
        self.mapping = 'mapping_on' if self.use_mapping else 'mapping_off'
        self.noise = f'noise_{int(self.defense_noise_ratio * 10)}' if self.add_noise else 'noise_zero'
        
        """
        数据集参数
        """
        self.feature_size = args.feature_size
        self.unique_labels = args.unique_labels
        self.n_classes = args.n_classes
        
        """
        加载模型
        """
        if self.classification:
            self.model_path = args.defense_model_path + '%s_%s_%s_%s_classification'%(self.residual, self.mapping, self.noise, self.encode_option)
        else:
            self.model_path = args.defense_model_path + '%s_%s_%s_%s'%(self.residual, self.mapping, self.noise, self.encode_option)
        # print(self.model_path)
        self.defense_model = th.load(self.model_path + '/defense_model', map_location=th.device('cpu'))
        self.agent = th.load(self.model_path + '/ppo', map_location=th.device('cpu'))
        self.mlp_transform = th.load(self.model_path + '/mlp_transform', map_location=th.device('cpu'))
        self.defense_model = self.defense_model.to(self.device)
        self.agent = self.agent.to(self.device)
        self.mlp_transform = self.mlp_transform.to(self.device)

        self.defense_model.eval()  
        self.mlp_transform.eval()
        self.agent.eval()
        
        """
        加载防御参数
        """
        self.defense_args = pickle.load(open(self.model_path + '/defense_args', 'rb'))

        self.defense_hidden_size = self.defense_args.defense_hidden_size
        self.defense_action_dim = self.defense_args.defense_action_dim
        # self.defense_model_type = self.defense_args.defense_model
        
        """
        确定编码规则
        """
        self.length = 0
        if self.encode_option == 0:
            self.seq_memory = th.zeros(self.max_sequence_length, self.n_classes * args.target_hidden_size, device = self.device)
        elif self.encode_option == 1:
            self.seq_memory = th.zeros(self.max_sequence_length, self.n_classes * (self.defense_bins + 1), device = self.device)
        else:
            self.seq_memory = th.zeros(self.max_sequence_length, self.n_classes * (args.target_hidden_size + self.defense_bins + 1), device = self.device)

    def detect(self, g, logits, embs):
        """
        确保logits和embs已detach
        """
        logits = logits.detach()
        embs = embs.detach()
        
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
        confedence_dist_features = th.zeros(self.n_classes, self.defense_args.defense_bins, device = self.device)
        class_dist_features = th.zeros(self.n_classes, device = self.device)
        emb_features = th.zeros(self.n_classes, hidden_size, device = self.device)

        """
        获取置信度分布向量
        """
        for label in range(self.n_classes):
            """
            获得分类标签为label的所有预测置信度
            """
            idx = (labels == label).nonzero().squeeze()
            confidence_idx = confidence[idx]

            """
            根据桶的数量获得置信度区间分布
            """
            if not confidence_idx.shape:
                confidence_idx = th.tensor([confidence_idx])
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
        class_dist_features = class_dist_features / g.num_nodes()
        
        """
        获取embs分布向量
        """
        if self.defense_args.feature_random:
            """
            随机选择若干节点作为嵌入表示特征的输入
            """
            selected = g.nodes()[th.randperm(g.num_nodes())[:self.n_classes]]
            for i, node in enumerate(g.nodes()[selected]):
                emb_features[i] = th.mean(embs[g.successors(node)], dim=0)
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
                    emb_features[label] = th.mean(embs[g.successors(closest_idx)], dim=0)
        emb_features = emb_features.view(-1)

        """
        编码方式有三种：（1）嵌入表示特征；（2）置信度分布特征+分类结果数量特征；（3）嵌入表示特征+置信度分布特征+分类结果数量特征
        """
        if self.encode_option == 0:
            seq_embs = emb_features
        elif self.encode_option == 1:
            seq_embs = th.cat([confedence_dist_features, class_dist_features])
        else:
            seq_embs = th.cat([confedence_dist_features, class_dist_features, emb_features])

        """
        缓存编码序列
        """
        if self.length < self.max_sequence_length:
            self.seq_memory[self.length] = seq_embs
            self.length += 1
            return 0
        else:
            if self.length > self.max_sequence_length:
                shifted = self.seq_memory[1:]
                self.seq_memory = th.cat([shifted, seq_embs.unsqueeze(0)])
            """
            编码序列存满后开始检测
            """
            all_inputs = self.seq_memory.unsqueeze(0)

            """
            输入defense_model获得隐藏状态
            """
            if self.classification:
                logits = self.defense_model.process_sequence(all_inputs)
                predicted = th.argmax(logits, dim = 1)
                return predicted.item()
            else:
                hidden_states = self.defense_model.process_sequence(all_inputs)
                
                prob_factors = th.zeros(1, self.length, self.defense_action_dim, device=self.device)
                prob_factors[:, 0, :] = 1.0 / self.defense_action_dim

                all_actions = []
                
                for t in range(self.length):
                    current_hidden_state = hidden_states[:, t, :]
                    if self.use_mapping:
                        current_prob_factor = prob_factors[:, t, :]
                        current_custom_state = (self.mlp_transform(current_prob_factor) * current_hidden_state)
                    else:
                        current_custom_state = current_hidden_state

                    actions, log_probs, entropies, probs, _ = self.agent.select_action(
                        current_custom_state.view(-1, self.defense_hidden_size)
                    )
                    
                    all_actions.append(actions)

                    # 为下一步准备 prob_factors
                    if self.use_mapping and t + 1 < self.length:
                        prob_factors[:, t + 1, :] = probs
                    
                actions = th.stack(all_actions, dim=1)
                actions = actions.view(1, self.length)
                
                return actions[0][-1].item()