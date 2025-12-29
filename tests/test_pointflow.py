import torch

from src.cnfs import CNFDecoder, CNFPrior
from src.encoder import PointEncoder
from src.pointflow import PointFlow


def test_pointflow_forward_and_sample():
    torch.manual_seed(0)
    batch_size = 2
    num_points = 16
    dz = 8

    encoder = PointEncoder(dz=dz)
    cnf_prior = CNFPrior(dz=dz, hidden_dim=16)
    cnf_decoder = CNFDecoder(dz=dz, hidden_dim=32)
    model = PointFlow(encoder, cnf_prior, cnf_decoder, dz=dz)

    x = torch.randn(batch_size, 3, num_points)
    loss = model(x)

    assert torch.isfinite(loss).all()
    assert loss.shape == ()

    samples = model.sample(batch_size=batch_size, num_points=num_points, device="cpu")
    assert samples.shape == (batch_size, 3, num_points)
