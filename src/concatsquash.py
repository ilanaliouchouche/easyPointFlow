import torch
import torch.nn as nn

class ConcatSquash(nn.Module):
    
    def __init__(self,
                 input_dim: int,
                 hidden_dim: int,
                 context_dim: int) -> None:
        super().__init__()

        self.linear_x = nn.Conv1d(input_dim, hidden_dim, 1)
        
        self.linear_sig_ctx = nn.Conv1d(context_dim, hidden_dim, 1)
        
        self.linear_bias_ctx = nn.Conv1d(context_dim, hidden_dim, 1)

    def forward(self,
                x: torch.Tensor,  # B, D, N 
                ctx: torch.Tensor):  # B, 1+d, 1

        gate = torch.sigmoid(self.linear_sig_ctx(ctx))
        bias = self.linear_bias_ctx(ctx)
        
        return self.linear_x(x) * gate + bias