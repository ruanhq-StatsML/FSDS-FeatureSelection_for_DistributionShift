"""OliO integration, paired views and numerical checks."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
from timeseries_config import _OliOHead, _olio_views, train


@pytest.mark.parametrize("name", ["patchtst", "itransformer"])
def test_olio_train(name):
    x = np.random.default_rng(27).normal(size=(12, 16, 3)).astype(np.float32)
    fit, pred = train(name, x[:9], x[:9, -1, 0], x[9:], seed=9, width=8,
                      heads=2, epochs=1, batch_size=4, pretrain_method="olio",
                      pretrain_epochs=1)
    assert len(fit["pretrain_losses"]) == 1
    assert 0 <= fit["pretrain_losses"][0] <= 2
    assert pred.shape == (3,) and np.isfinite(pred).all()
    assert not any(isinstance(m, _OliOHead) for m in fit["model"].modules())


def test_olio_crops_never_cross_rows():
    x = torch.arange(2*16*3).reshape(2, 16, 3)
    a, b = _olio_views(x, tau=1, max_tau=2).chunk(2)
    assert torch.equal(a[:, 2:], x[:, :-2])
    assert torch.equal(b[:, 2:], x[:, 1:-1])
    assert not a[:, :2].any() and not b[:, :2].any()


def test_olio_matches_individual_shifts_and_stop_gradient():
    # Independent direct F.linear formulation of the upstream per-channel loss.
    torch.manual_seed(4)
    head = _OliOHead(8, 3).double().eval()
    a, b = torch.randn(2, 4, 3, 8, dtype=torch.float64, requires_grad=True).unbind()
    actual = head(a, b, 2)
    terms = []
    for i, project in enumerate(head.projectors):
        p, q = project(a[:, i]) + head.position[i], project(b[:, i]) + head.position[i]
        k = head.raw_K[i].triu(1)
        for src, dst, tau in ((p, q, 2), (q, p, -2)):
            pred = torch.nn.functional.linear(src, torch.matrix_exp(tau*k), tau*head.bias[i])
            terms.append(1 - torch.cosine_similarity(pred, dst.detach(), dim=-1).mean())
    expected = torch.stack(terms).mean()
    torch.testing.assert_close(actual, expected)
    params = (a, b, head.raw_K, head.bias)
    torch.testing.assert_close(torch.autograd.grad(actual, params),
                               torch.autograd.grad(expected, params))
