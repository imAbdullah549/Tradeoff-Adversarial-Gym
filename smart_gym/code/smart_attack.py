import torch
from torch import nn
from autoattack.autopgd_base import APGDAttack


class BinaryAPGDAdapter(nn.Module):
    """Convert one binary logit to two class scores."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        z = self.model(x).reshape(-1)
        return torch.stack((-z / 2, z / 2), dim=1)


def apgd_ce_attack(
    model,
    x,
    y,
    epsilon_255,
    seed=42,
    n_iter=40,
    n_restarts=1,
):
    """APGD-CE for the Gym's binary image classifier."""

    model.eval()
    wrapped = BinaryAPGDAdapter(model).eval()

    x = x.detach().float()
    y = torch.as_tensor(
        y, dtype=torch.long, device=x.device
    ).reshape(-1)

    attack = APGDAttack(
        predict=wrapped,
        n_iter=n_iter,
        norm="Linf",
        n_restarts=n_restarts,
        eps=epsilon_255 / 255.0,
        seed=seed,
        loss="ce",
        device=x.device,
        verbose=False,
    )

    with torch.enable_grad():
        x_adv = attack.perturb(x, y).detach()

    # Validate perturbation constraints
    delta = (
        (x_adv - x).abs()
        .flatten(1).max(1).values
    )

    assert torch.all(delta <= epsilon_255 / 255 + 1e-5)
    assert x_adv.min() >= -1e-6
    assert x_adv.max() <= 1 + 1e-6

    return x_adv
