import torch
import torch.nn as nn
import numpy as np
from torchdiffeq import odeint_adjoint as odeint

class MovingBatchNorm1d(nn.Module):
    def __init__(self, num_features, eps=1e-5, momentum=0.1):
        super().__init__()
        self.register_buffer('running_mean', torch.zeros(num_features))
        self.register_buffer('running_var', torch.ones(num_features))
        self.gamma = nn.Parameter(torch.ones(num_features))
        self.beta = nn.Parameter(torch.zeros(num_features))
        self.eps = eps
        self.momentum = momentum

    def forward(self, x, logpx=None, reverse=False):
        # B, D, N
        if not reverse:
            if self.training:
                with torch.no_grad():
                    batch_mean = x.mean(dim=(0, 2))
                    batch_var = x.var(dim=(0, 2))
                    self.running_mean.mul_(1 - self.momentum).add_(batch_mean * self.momentum)
                    self.running_var.mul_(1 - self.momentum).add_(batch_var * self.momentum)
            
            mean = self.running_mean.view(1, -1, 1)
            std = torch.sqrt(self.running_var + self.eps).view(1, -1, 1)
            gamma = self.gamma.view(1, -1, 1)
            beta = self.beta.view(1, -1, 1)

            x = (x - mean) / std * gamma + beta
            if logpx is not None:
                logdet = torch.sum(torch.log(torch.abs(self.gamma)) - torch.log(std.view(-1)))
                logpx = logpx - logdet
            return x, logpx
        else:
            mean = self.running_mean.view(1, -1, 1)
            std = torch.sqrt(self.running_var + self.eps).view(1, -1, 1)
            gamma = self.gamma.view(1, -1, 1)
            beta = self.beta.view(1, -1, 1)

            x = (x - beta) / gamma * std + mean
            return x

class ODEfunc(nn.Module):
    def __init__(self, model, z=None):
        super().__init__()
        self.model = model
        self.z = z # B, Dz, 1
        self.noise = None

    def forward(self, t, states):
        x = states[0] # B, D, N
        logpx = states[1] # B, 1, N
        
        with torch.set_grad_enabled(True):
            x.requires_grad_(True)
            if self.z is not None:
                dx_dt = self.model(t, x, self.z)
            else:
                dx_dt = self.model(t, x)

            if self.noise is None:
                self.noise = torch.randn_like(dx_dt)
            
            vjp = torch.autograd.grad(dx_dt, x, self.noise, create_graph=True)[0]
            tr_jac = (vjp * self.noise).sum(dim=1, keepdim=True) # B, 1, N

        return dx_dt, -tr_jac

class PointFlow(nn.Module):
    def __init__(self, encoder, cnf_prior, cnf_decoder, dz=128):
        super().__init__()
        self.encoder = encoder
        self.cnf_prior = cnf_prior
        self.cnf_decoder = cnf_decoder
        self.dz = dz
        
        self.mbn_prior = MovingBatchNorm1d(dz)
        self.mbn_dec = MovingBatchNorm1d(3)
        
        self.t0 = 0.0
        self.t1 = nn.Parameter(torch.tensor([1.0]))

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def standard_normal_logprob(self, z):
        dim = z.size(1)
        log_z = -0.5 * dim * np.log(2 * np.pi) - 0.5 * (z ** 2).sum(dim=1)
        return log_z

    def forward(self, x):
        batch_size = x.size(0)
        num_points = x.size(2)
        
        mu, logvar = self.encoder(x)
        
        entropy = 0.5 * self.dz * (1.0 + np.log(2 * np.pi)) + 0.5 * logvar.sum(dim=1)
        
        z = self.reparameterize(mu, logvar)
        z_view = z.unsqueeze(-1) # B, Dz, 1

        z_norm, logdet_mbn_prior = self.mbn_prior(
            z_view,
            torch.zeros(batch_size, 1, 1).to(x)
        )
        
        t_space = torch.tensor([self.t1, self.t0]).to(x)
        prior_func = ODEfunc(self.cnf_prior)
        
        state_z = odeint(
            prior_func, 
            (z_norm, torch.zeros(batch_size, 1, 1).to(x)), 
            t_space, 
            method='dopri5', atol=1e-5, rtol=1e-5
        )
        
        w = state_z[0][-1]
        delta_logp_prior = state_z[1][-1]
        
        logpw = self.standard_normal_logprob(w.squeeze(-1))
        logpz = logpw - delta_logp_prior.view(-1) - logdet_mbn_prior.view(-1)

        x_norm, logdet_mbn_dec = self.mbn_dec(
            x,
            torch.zeros(batch_size, 1, num_points).to(x)
        )
        
        dec_func = ODEfunc(self.cnf_decoder, z=z_view)
        
        state_x = odeint(
            dec_func,
            (x_norm, torch.zeros(batch_size, 1, num_points).to(x)),
            t_space,
            method='dopri5', atol=1e-5, rtol=1e-5
        )
        
        y = state_x[0][-1]
        delta_logp_recon = state_x[1][-1]
        
        logpy = self.standard_normal_logprob(y)
        logpy = -0.5 * 3 * np.log(2 * np.pi) - 0.5 * (y ** 2).sum(dim=1) # B, N
        logpy = logpy.sum(dim=1) # B

        delta_logp_recon_sum = delta_logp_recon.sum(dim=2).view(-1)
        logdet_mbn_dec_sum = logdet_mbn_dec.sum(dim=2).view(-1)
        
        logpx_given_z = logpy - delta_logp_recon_sum - logdet_mbn_dec_sum

        elbo = logpz + logpx_given_z + entropy
        loss = -elbo.mean()
        
        return loss

    def sample(self, batch_size=1, num_points=2048, device='cuda'):
        self.eval()
        
        with torch.no_grad():
            w = torch.randn(batch_size, self.dz, 1).to(device)
            
            t_space = torch.tensor([self.t0, self.t1]).to(device)
            prior_func = ODEfunc(self.cnf_prior)
            
            dummy_logp = torch.zeros(batch_size, 1, 1).to(device)
            
            z_norm, _ = odeint(prior_func, (w, dummy_logp), t_space, method='dopri5')
            z_norm = z_norm[-1]
            
            z = self.mbn_prior(z_norm, reverse=True)
            
            y = torch.randn(batch_size, 3, num_points).to(device)
            dummy_logp_points = torch.zeros(batch_size, 1, num_points).to(device)
            
            dec_func = ODEfunc(self.cnf_decoder, z=z)
            
            x_norm, _ = odeint(dec_func, (y, dummy_logp_points), t_space, method='dopri5')
            x_norm = x_norm[-1]
            
            x = self.mbn_dec(x_norm, reverse=True)
            
            return x
