import torch
import torch.nn as nn

class PointEncoder(nn.Module):

    def __init__(self,
                 dz: int = 128) -> None:
        super().__init__()
        
        self.conv1 = nn.Conv1d(3, 128, 1)   # B, 128, N
        self.conv2 = nn.Conv1d(128, 128, 1) # B, 128, N
        self.conv3 = nn.Conv1d(128, 256, 1) # B, 256, N
        self.conv4 = nn.Conv1d(256, 512, 1) # B, 512, N
        
        self.mlp = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU()
        )

        self.fc_mu = nn.Linear(128, dz)
        self.fc_logvar = nn.Linear(128, dz)

    def forward(self,
                x: torch.Tensor  # B, 3, N
                ) -> torch.Tensor:  

        x = torch.relu(self.conv1(x)) # B, 128, N
        x = torch.relu(self.conv2(x)) # B, 128, N
        x = torch.relu(self.conv3(x)) # B, 256, N
        x = torch.relu(self.conv4(x)) # B, 512, N
        
        x = torch.max(x, dim=-1)[0]   # B, 512
        
        h = self.mlp(x)               # B, Dz

        mu = self.fc_mu(h)            # B, Dz
        logvar = self.fc_logvar(h)    # B, Dz

        return mu, logvar