import torch
import torch.nn as nn
from .concatsquash import ConcatSquash

class CNFPrior(nn.Module):
    def __init__(self,
                 dz: int = 128,
                 hidden_dim: int = 256):
        
        super().__init__()
        
        self.cs1 = ConcatSquash(dz, hidden_dim, 1)
        self.cs2 = ConcatSquash(hidden_dim, hidden_dim, 1)
        self.cs3 = ConcatSquash(hidden_dim, dz, 1)
        self.tanh = nn.Tanh()

    def forward(self,
                t: torch.Tensor,
                z: torch.Tensor) -> torch.Tensor:
        
        ctx = t.view(1, 1, 1).expand(z.size(0), 1, 1) # B, 1, 1

        out = self.tanh(self.cs1(z, ctx))   # B, H, 1
        out = self.tanh(self.cs2(out, ctx)) # B, H, 1
        dx_dt = self.cs3(out, ctx)          # B, Dz, 1
        
        return dx_dt
    
class CNFDecoder(nn.Module):
    def __init__(self,
                 dz: int = 128,
                 hidden_dim: int = 512):
        
        super().__init__()
        context_dim = 1 + dz
        
        self.cs1 = ConcatSquash(3, hidden_dim, context_dim)
        self.cs2 = ConcatSquash(hidden_dim, hidden_dim, context_dim)
        self.cs3 = ConcatSquash(hidden_dim, hidden_dim, context_dim)
        self.cs4 = ConcatSquash(hidden_dim, 3, context_dim)
        self.tanh = nn.Tanh()

    def forward(self,
                t: torch.Tensor,
                x: torch.Tensor,
                z: torch.Tensor) -> torch.Tensor:
        
        batch_size = x.size(0)
        
        t_ctx = t.view(1, 1, 1).expand(batch_size, 1, 1) # B, 1, 1
        
        ctx = torch.cat([t_ctx, z], dim=1) # B, 1+dz, 1

        out = self.tanh(self.cs1(x, ctx))   # B, 512, N
        out = self.tanh(self.cs2(out, ctx)) # B, 512, N
        out = self.tanh(self.cs3(out, ctx)) # B, 512, N
        dx_dt = self.cs4(out, ctx)          # B, 3, N
        
        return dx_dt
