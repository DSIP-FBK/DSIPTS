"""Shape, leakage and freezing tests for the Saturn wrapper (random weights, no download, a few seconds on CPU).

Saturn is an optional dependency (CC BY-NC-SA 4.0): pip install git+https://github.com/Forgis-Labs/Saturn
Run: cd dsipts && .venv/bin/python -m pytest tests/test_saturn.py -q
"""
import pytest
import torch

pytest.importorskip('saturn')
from dsipts import Saturn

B, L, H = 4, 40, 12          # L not a multiple of 16 -> the encoder pads
PAST = ['cov', 'temp', 'load', 'wind']
FUT = ['wind', 'temp', 'load', 'solar_fc']    # 'load' is a target that is also future -> must be ignored
CAT_PAST = ['hour', 'event']
CAT_FUT = ['dow', 'hour']
CARD = {'hour': 24, 'event': 3, 'dow': 7}
TGT = ['load', 'cov']


def make_model(**kw):
    torch.manual_seed(0)
    conf = dict(verbose=False, past_steps=L, future_steps=H, past_channels=len(PAST), future_channels=len(FUT),
                out_channels=len(TGT), embs_past=[CARD[c] for c in CAT_PAST], embs_fut=[CARD[c] for c in CAT_FUT],
                quantiles=[0.1, 0.5, 0.9], model_path='saturn-1m', pretrained=False, dropout_rate=0.0,
                last_steps=16)
    conf.update(kw)
    return Saturn(**conf)


def make_batch():
    g = torch.Generator().manual_seed(1)
    return {
        'x_num_past': torch.randn(B, L, len(PAST), generator=g)*3+10,
        'x_num_future': torch.randn(B, H, len(FUT), generator=g),
        'x_cat_past': torch.stack([torch.randint(0, CARD[c], (B, L), generator=g) for c in CAT_PAST], -1),
        'x_cat_future': torch.stack([torch.randint(0, CARD[c], (B, H), generator=g) for c in CAT_FUT], -1),
        'y': torch.randn(B, H, len(TGT), generator=g),
        'idx_target': torch.tensor([[PAST.index(t) for t in TGT]]*B),
        'idx_target_future': torch.tensor([[FUT.index('load')]]*B),
    }


@pytest.mark.parametrize('readout', ['middle', 'final'])
@pytest.mark.parametrize('kw', [dict(), dict(quantiles=[]), dict(use_past_covariates=False), dict(last_steps=0),
                                dict(last_steps=L), dict(anchor="mean")])
def test_shape(readout, kw):
    m = make_model(readout=readout, **kw).eval()
    out = m(make_batch())
    assert out.shape == (B, H, len(TGT), m.mul)
    assert torch.isfinite(out).all()


def test_no_future_covariates():
    m = make_model(future_channels=0, embs_fut=[]).eval()
    b = make_batch(); del b['x_num_future']; del b['x_cat_future']; del b['idx_target_future']
    assert m(b).shape == (B, H, len(TGT), 3)


def test_forward_ignores_y_and_future_target():
    m = make_model().eval()
    b = make_batch()
    out1 = m(b)
    b2 = dict(b); b2['y'] = b['y']*100+7
    xf = b['x_num_future'].clone(); xf[:, :, FUT.index('load')] += 50.0; b2['x_num_future'] = xf
    assert torch.equal(out1, m(b2))


def test_future_covariates_whole_horizon():
    """a covariate at step h changes every step (whole-horizon summary g), and step h also through the local MLP;
    without the local MLP path (mlp zeroed) step h is not special"""
    m = make_model().eval()
    b = make_batch()
    out1 = m(b)
    h = 5
    xf = b['x_num_future'].clone(); xf[:, h, FUT.index('solar_fc')] += 5.0
    b2 = dict(b); b2['x_num_future'] = xf
    diff = (m(b2)-out1).abs().amax(dim=(0, 2, 3))
    assert torch.all(diff > 0)
    ## no whole-horizon path (zero the projection): the change is seen at step h only, through the local MLP
    torch.nn.init.zeros_(m.fut_proj.weight)
    diff = (m(b2)-m(b)).abs().amax(dim=(0, 2, 3))
    assert diff[h] > 0 and torch.all(diff[torch.arange(H) != h] == 0)


@pytest.mark.parametrize('anchor', ['mean', 'last'])
def test_output_scale(anchor):
    """a zero head returns the anchor of each target (window mean, or last value = persistence): the head works
    in the standardised space. (The encoder is NOT scale invariant: Saturn re-injects log(mu), log(sigma).)"""
    m = make_model(anchor=anchor).eval()
    torch.nn.init.zeros_(m.mlp[-1].weight); torch.nn.init.zeros_(m.mlp[-1].bias)
    b = make_batch()
    xt = b['x_num_past'][:, :, [PAST.index(t) for t in TGT]]
    a = xt.mean(dim=1) if anchor=='mean' else xt[:, -1]
    torch.testing.assert_close(m(b), a[:, None, :, None].expand(B, H, len(TGT), 3))


def _blind_head(m, ls):
    """zero the weights that read the encoder tokens: the head then sees only the raw last values"""
    nd = m.encoder.d_model*(-(-m.past_steps//16))
    with torch.no_grad():
        m.in_window.weight[:, :nd] = 0


def test_last_steps_reach_the_head():
    """swap the last two values of a target (same window statistics): with the head blind to the encoder tokens, the
    forecast changes only through the raw last values, so with last_steps=0 it must not change"""
    b = make_batch()
    xp = b['x_num_past'].clone(); j = PAST.index(TGT[0]); xp[:, [-1, -2], j] = xp[:, [-2, -1], j]
    b2 = dict(b); b2['x_num_past'] = xp
    for ls, changes in [(16, True), (0, False)]:
        m = make_model(last_steps=ls, anchor='mean').eval()   # with 'last' the swapped last value moves the output by itself
        _blind_head(m, ls)
        ## (mean / std of the swapped window are equal up to float rounding)
        assert (not torch.allclose(m(b), m(b2), atol=1e-5)) == changes


def test_head_size():
    """the shared-MLP head is small: at the paper's weather setting (144 steps, H=60, saturn-10m width 320) the
    first (per-step, removed) head had 6.2M"""
    m = make_model(model_path='saturn-10m', past_steps=144, future_steps=60, quantiles=[])
    n_head = sum(p.numel() for n, p in m.named_parameters() if not n.startswith('encoder.'))
    assert n_head < 1_000_000, n_head


def test_freeze_backbone():
    m = make_model(freeze='backbone')
    assert not any(p.requires_grad for p in m.encoder.parameters())
    assert all(p.requires_grad for n, p in m.named_parameters() if not n.startswith('encoder.'))
    m.train()
    assert not m.encoder.training and m.mlp.training
    m2 = make_model(freeze='none')
    assert all(p.requires_grad for p in m2.encoder.parameters())


def test_backward():
    m = make_model(freeze='none').train()
    m(make_batch()).sum().backward()
    assert m.encoder.blocks[0].qkv.weight.grad is not None
    assert m.mlp[-1].weight.grad is not None
