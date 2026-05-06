import torch as th
import torch.nn as nn

class GRU(nn.Module):
    def __init__(self, input_size, hidden_size, action_size, use_residual = False):
        super(GRU, self).__init__()
        self.prev_policy_dist = None
        self.use_residual = use_residual
        self.hidden_size = hidden_size
        self.action_size = action_size

        self.Wz = nn.Linear(input_size + hidden_size, hidden_size)

        self.Wr = nn.Linear(input_size + hidden_size, hidden_size)

        self.Wh = nn.Linear(input_size + hidden_size, hidden_size)
        
        """
        确定是否使用残差
        """
        if self.use_residual:
            self.Wg = nn.Linear(input_size * 2, input_size)
            self.bg = nn.Parameter(th.zeros(input_size))


    def forward(self, h_it, h_it_m1, hidden_state):
        if self.use_residual:
            """
            是否使用上一时刻状态的残差
            """
            delta_it = h_it - h_it_m1
            concat_input = th.cat((delta_it, h_it), dim=-1)
            g_t = th.sigmoid(self.Wg(concat_input) + self.bg)
            x_t = g_t * delta_it + (1 - g_t) * h_it
        else:
            x_t = h_it

        combined = th.cat((x_t, hidden_state), dim=-1)
        z_t = th.sigmoid(self.Wz(combined))
        r_t = th.sigmoid(self.Wr(combined))

        r_h_prev = r_t * hidden_state
        combined_candidate = th.cat((x_t, r_h_prev), dim=-1)
        h_tilde = th.tanh(self.Wh(combined_candidate))

        h_next = (1 - z_t) * hidden_state + z_t * h_tilde
        return h_next


    def process_sequence(self, inputs, hidden_state=None):
        batch_size, seq_len, input_size = inputs.size()
        
        if hidden_state is None:
            hidden_state = th.zeros(batch_size, self.hidden_size, device=inputs.device)

        outputs = []
        h_it_m1 = th.zeros(batch_size, input_size, device=inputs.device)

        for t in range(seq_len):
            h_it = inputs[:, t, :]  
            hidden_state = self.forward(h_it, h_it_m1, hidden_state)
            outputs.append(hidden_state.unsqueeze(1))
            
            h_it_m1 = h_it  
        return th.cat(outputs, dim=1)

"""
用于分类
"""
class StandardGRU(nn.Module):
    def __init__(self, input_size, hidden_size, dropout = 0.3):
        super(StandardGRU, self).__init__()
        self.hidden_size = hidden_size
        self.gru = nn.GRU(input_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, 2)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, hidden_state=None):
        """
        x: [batch_size, seq_len, input_size]
        """
        output, hidden_n = self.gru(x, hidden_state)
        hidden_n = self.dropout(hidden_n[-1])  # 取最后一层的输出 [batch_size, hidden_dim]
        output = self.fc(hidden_n)  # [batch_size, num_classes]
        # return outputs, (h_n, c_n)
        return output, hidden_n

    def process_sequence(self, x, hidden_state=None):
        output, hidden_n = self.forward(x, hidden_state)
        return output