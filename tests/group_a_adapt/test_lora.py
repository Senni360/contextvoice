import torch

from contextvoice.group_a.adapt.lora import LowRankLinear


def test_zero_initial_delta_and_only_adapter_gradients():
    torch.manual_seed(1)
    base = torch.nn.Linear(5, 7).requires_grad_(False)
    adapter = LowRankLinear(base, rank=2, alpha=4)
    x = torch.randn(3, 5)
    assert torch.equal(adapter(x), base(x))
    adapter(x).sum().backward()
    assert adapter.b.grad.abs().sum() > 0
    assert base.weight.grad is None
