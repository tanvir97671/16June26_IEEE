import torch

from portal_nf.model import PortalNet


def test_portal_forward_and_backward() -> None:
    model = PortalNet(
        num_numeric=4,
        categorical_cardinalities=[8, 16],
        num_domains=2,
        token_dim=16,
        num_heads=4,
        num_layers=1,
        feedforward_multiplier=2,
        dropout=0.0,
    )
    output = model(
        torch.randn(6, 4),
        torch.zeros(6, 4, dtype=torch.bool),
        torch.stack(
            [torch.randint(0, 8, (6,)), torch.randint(0, 16, (6,))], dim=1
        ),
        mask_probability=0.25,
        domain_coefficient=1.0,
    )
    assert output.binary_logits.shape == (6,)
    assert output.family_logits.shape == (6, 7)
    assert output.domain_logits.shape == (6, 2)
    assert output.mask.any()
    loss = (
        output.binary_logits.square().mean()
        + output.family_logits.square().mean()
        + output.domain_logits.square().mean()
        + output.reconstructed_tokens.square().mean()
    )
    loss.backward()

