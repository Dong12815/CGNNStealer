import torch.nn as nn
import torch.nn.functional as F
import torch as th
import torch.optim as optim
from torch.distributions import Categorical

class PolicyNetwork(nn.Module):
    def __init__(self, state_dim, action_dim):
        super(PolicyNetwork, self).__init__()
        self.fc1 = nn.Linear(state_dim, 64)
        self.fc2 = nn.Linear(64, 64)
        self.action_layer = nn.Linear(64, action_dim)
        self.value_layer = nn.Linear(64, 1)

    def forward(self, state):
        x = th.relu(self.fc1(state))
        x = th.relu(self.fc2(x))
        action_logits = self.action_layer(x)
        state_value = self.value_layer(x)
        return action_logits, state_value

class PPOAgent(nn.Module):
    def __init__(self, learning_rate, batch_size, K_epochs, state_dim, action_dim, gru, mlp, clip_epsilon, entropy_coef, device):
        super(PPOAgent, self).__init__()
        self.policy = PolicyNetwork(state_dim, action_dim).to(device)
        self.optimizer = optim.Adam(
            list(self.policy.parameters()) + list(gru.parameters()) + list(mlp.parameters()),
            lr=learning_rate
        )
        self.policy_old = PolicyNetwork(state_dim, action_dim).to(device)
        self.policy_old.load_state_dict(self.policy.state_dict())
        self.mse_loss = nn.MSELoss()
        self.batch_size = batch_size
        self.K_epochs = K_epochs
        self.device = device
        self.hidden_size = state_dim
        self.clip_epsilon = clip_epsilon
        self.entropy_coef = entropy_coef
        self.gru = gru
        self.mlp = mlp

    def select_action(self, state):
        if isinstance(state, th.Tensor):
            state = state.clone().detach().to(self.device)
        else:
            state = th.tensor(state, dtype=th.float).to(self.device)

        with th.no_grad():
            action_logits, state_values = self.policy_old(state)
        probs = th.softmax(action_logits, dim=-1)
        dist = Categorical(probs)
        actions = dist.sample()
        log_probs = dist.log_prob(actions)
        entropy = dist.entropy()

        return actions, log_probs, entropy, probs, state_values
        
    
    def evaluate(self, state, old_actions):
        device = next(self.policy.parameters()).device
        if isinstance(state, th.Tensor):
            state = state.clone().to(device)
        else:
            state = th.tensor(state, dtype=th.float).to(device)

        action_logits, state_values = self.policy(state)
        probs = th.softmax(action_logits, dim=-1)
        # 2. 构建分类分布 
        dist = Categorical(probs)
        
        # 3. 评估“旧动作”在“新策略”下的对数概率
        log_probs = dist.log_prob(old_actions)
        
        # 4. 计算策略熵，用于鼓励探索
        entropy = dist.entropy()
        
        # 确保 state_values 的维度是 (N,)，方便后续与 returns 算 MSE 误差
        state_values = th.squeeze(state_values)
        
        return log_probs, state_values, entropy

    def update(self, memory):
        self.policy.train()
        self.gru.train()
        self.mlp.train()
        
        old_inputs = th.cat(memory.inputs, dim=0).detach()         # (batch_size, max_seq_len, embedding_dim)
        old_prob_factors = th.cat(memory.prob_factors, dim=0).detach() # (batch_size, max_seq_len, action_dim)
        old_masks = th.cat(memory.masks, dim=0).detach()           # (batch_size, max_seq_len)
        old_actions = th.cat(memory.actions, dim=0).detach()       
        old_log_probs = th.cat(memory.log_probs, dim=0).detach()
        
        for _ in range(self.K_epochs):
            hidden_states = self.gru.process_sequence(old_inputs)
            # 应用 mask 防止 padding 干扰
            masked_hidden_states = hidden_states * old_masks.unsqueeze(-1)
            custom_hidden_states = self.mlp(old_prob_factors) * masked_hidden_states

            # 过滤掉 mask 为 0 的 padding 部分，只对有效步进行 RL 更新
            valid_indices = old_masks.view(-1).nonzero(as_tuple=True)[0]

            flat_custom_hidden_states = custom_hidden_states.view(-1, self.hidden_size)[valid_indices]
            flat_old_actions = old_actions.view(-1)[valid_indices]
            flat_old_log_probs = old_log_probs.view(-1)[valid_indices]
            flat_returns = memory.returns.view(-1)[valid_indices]
            flat_advantages = memory.advantages.view(-1)[valid_indices]

            log_probs, state_values, dist_entropy = self.evaluate(flat_custom_hidden_states, flat_old_actions)

            # print(log_probs.shape)
            # print(old_log_probs.shape)
            ratios = th.exp(log_probs - flat_old_log_probs)
            surr1 = ratios * flat_advantages
            surr2 = th.clamp(ratios, 1 - self.clip_epsilon, 1 + self.clip_epsilon) * flat_advantages

            loss = -th.min(surr1, surr2).mean() + \
                   0.5 * self.mse_loss(state_values.squeeze(), flat_returns) - \
                   self.entropy_coef * dist_entropy.mean()
            
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

        self.policy_old.load_state_dict(self.policy.state_dict())