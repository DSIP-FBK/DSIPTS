"""Leakage and causality tests for the JEPA model (a few seconds on CPU, no training).

Run: cd dsipts && .venv/bin/python -m pytest tests/test_jepa.py -q
"""
import pytest
import torch

from dsipts import JEPA

B, L, H = 4, 40, 20          # L, H not multiple of patch_len=8 -> padding paths are exercised
P = 8
# past variables: [cov_past_only, temp (also future), load (target), wind (also future)]
PAST = ['cov', 'temp', 'load', 'wind']
FUT = ['wind', 'temp', 'solar_fc']            # solar_fc is future only
CAT_PAST = ['hour', 'event']                  # event is past-only
CAT_FUT = ['dow', 'hour']                     # dow is future only
CARD = {'hour': 24, 'event': 3, 'dow': 7}


NORMS = ['last', 'none', 'revin']


def make_model(rollout='causal', randomize_head=True, n_context_tokens=3, **kw):
    torch.manual_seed(0)
    m = JEPA(verbose=False, past_steps=L, future_steps=H, past_channels=len(PAST), future_channels=len(FUT),
             out_channels=1, embs_past=[CARD[c] for c in CAT_PAST], embs_fut=[CARD[c] for c in CAT_FUT],
             quantiles=[0.1, 0.5, 0.9], patch_len=P, d_model=32, n_head=4, d_ff=64, n_layer_encoder=2,
             n_layer_predictor=2, dropout_rate=0.0, n_context_tokens=n_context_tokens, rollout=rollout,
             future_num_in_past=[PAST.index(v) if v in PAST else -1 for v in FUT],
             future_cat_in_past=[CAT_PAST.index(v) if v in CAT_PAST else -1 for v in CAT_FUT], **kw)
    if randomize_head:
        ##normalization='last' starts from a zero output layer (= persistence): give it weights so that the
        ##tests can see the effect of the inputs
        torch.nn.init.normal_(m.decoder[-1].weight, std=0.1)
    return m


def make_batch():
    g = torch.Generator().manual_seed(1)
    return {
        'x_num_past': torch.randn(B, L, len(PAST), generator=g),
        'x_num_future': torch.randn(B, H, len(FUT), generator=g),
        'x_cat_past': torch.stack([torch.randint(0, CARD[c], (B, L), generator=g) for c in CAT_PAST], -1),
        'x_cat_future': torch.stack([torch.randint(0, CARD[c], (B, H), generator=g) for c in CAT_FUT], -1),
        'y': torch.randn(B, H, 1, generator=g),
        'idx_target': torch.tensor([[PAST.index('load')]]*B),
    }


@pytest.mark.parametrize('rollout', ['causal', 'recurrent'])
def test_shape(rollout):
    m = make_model(rollout).eval()
    out = m(make_batch())
    assert out.shape == (B, H, 1, 3)
    assert torch.isfinite(out).all()


@pytest.mark.parametrize('norm', NORMS)
@pytest.mark.parametrize('rollout', ['causal', 'recurrent'])
def test_forward_ignores_y(rollout, norm):
    m = make_model(rollout, normalization=norm).eval()
    b = make_batch()
    out1 = m(b)
    b2 = dict(b); b2['y'] = b['y']*100+7
    assert torch.equal(out1, m(b2))
    b3 = dict(b); del b3['y']
    assert torch.equal(out1, m(b3))


@pytest.mark.parametrize('norm', NORMS)
@pytest.mark.parametrize('rollout', ['causal', 'recurrent'])
def test_causal_in_future_covariates(rollout, norm):
    """changing the covariates from patch k on must not change the forecast of the patches before k"""
    m = make_model(rollout, normalization=norm).eval()
    b = make_batch()
    out1 = m(b)
    for k in range(1, (H+P-1)//P):
        b2 = dict(b)
        xf = b['x_num_future'].clone(); xf[:, k*P:] += 5.0
        cf = b['x_cat_future'].clone(); cf[:, k*P:] = (cf[:, k*P:]+1) % 7
        b2['x_num_future'], b2['x_cat_future'] = xf, cf
        out2 = m(b2)
        assert torch.allclose(out1[:, :k*P], out2[:, :k*P], atol=1e-6), f'patch < {k} changed'
        assert not torch.allclose(out1[:, k*P:], out2[:, k*P:]), 'future covariates have no effect'


def test_revin_uses_past_only():
    """revin: shifting the past level shifts the forecast by the same amount (statistics from the past only)"""
    m = make_model(normalization='revin').eval()
    b = make_batch()
    out1 = m(b)
    b2 = dict(b); x = b['x_num_past'].clone(); x[:, :, PAST.index('load')] += 10.0
    b2['x_num_past'] = x
    out2 = m(b2)
    assert torch.allclose(out2, out1+10.0, atol=1e-4)


def test_last_anchor_starts_from_persistence():
    """normalization='last': the untrained model returns the last observed value for every step and quantile"""
    m = make_model(normalization='last', randomize_head=False).eval()
    b = make_batch()
    out = m(b)
    last = b['x_num_past'][:, -1, PAST.index('load')].view(B, 1, 1, 1).expand_as(out)
    assert torch.allclose(out, last)


def test_last_keeps_level_in_inputs():
    """normalization='last' does not normalise the inputs: the encoder sees the level"""
    m = make_model(normalization='last').eval()
    b = make_batch()
    f1 = m._prepare(b)
    b2 = dict(b); x = b['x_num_past'].clone(); x[:, :, PAST.index('load')] += 10.0; b2['x_num_past'] = x
    f2 = m._prepare(b2)
    assert torch.allclose(f2['obs_past'][..., 0], f1['obs_past'][..., 0]+10.0)


def test_refuses_target_in_future():
    m = make_model().eval()
    b = make_batch(); b['idx_target_future'] = torch.tensor([[0]]*B)
    with pytest.raises(AssertionError):
        m(b)


def test_refuses_shifted_future():
    m = make_model().eval()
    b = make_batch(); b['x_num_future'] = torch.randn(B, H+2, len(FUT))
    with pytest.raises(AssertionError):
        m(b)


@pytest.mark.parametrize('norm', NORMS)
@pytest.mark.parametrize('rollout', ['causal', 'recurrent'])
def test_train_step_and_ema(rollout, norm):
    m = make_model(rollout, normalization=norm, var_weight=0.1).train()
    b = make_batch()
    t0 = [p.clone() for p in m.target_encoder.parameters()]
    loss, y_hat = m._compute_step_loss(b)
    loss.backward()
    assert all(p.grad is None for p in m.target_encoder.parameters()), 'gradient reached the EMA target encoder'
    assert m.encoder.proj.weight.grad is not None and m.act_proj.weight.grad is not None
    with torch.no_grad():
        for p in m.encoder.parameters():
            p.add_(0.01)
    m.on_train_batch_end(None, b, 0)
    assert any(not torch.equal(a, p) for a, p in zip(t0, m.target_encoder.parameters())), 'EMA not updated'
    # validation path: plain loss on y, no latent term
    m.eval()
    with torch.no_grad():
        lv, _ = m._compute_step_loss(b)
        assert torch.allclose(lv, m.compute_loss(b, m(b)))


def test_target_latents_causal_in_y():
    """the EMA target of future patch h only sees y up to patch h"""
    m = make_model().train()
    b = make_batch()
    f = m._prepare(b)
    z1 = m._target_latents(b, f)
    b2 = dict(b); y = b['y'].clone(); y[:, P:] += 3.0; b2['y'] = y
    z2 = m._target_latents(b2, m._prepare(b2))
    assert torch.allclose(z1[:, :1], z2[:, :1], atol=1e-6)
    assert not torch.allclose(z1[:, 1:], z2[:, 1:])


def test_ablation_no_jepa():
    m = make_model(jepa_weight=0.0).train()
    b = make_batch()
    loss, _ = m._compute_step_loss(b)
    assert torch.isfinite(loss)


def _grads(params):
    return [p.grad is not None and bool(p.grad.abs().sum() > 0) for p in params]


def test_pretrain_phase_latent_only():
    """pretraining: the y loss is absent (decoder gets no gradient), the encoder learns from the latent loss"""
    m = make_model(pretrain_steps=2).train()
    b = make_batch()
    loss, _ = m._compute_step_loss(b)
    loss.backward()
    assert not any(_grads(m.decoder.parameters())), 'decoder trained during pretraining'
    assert any(_grads(m.encoder.parameters())) and any(_grads(m._predictor_params()))
    b2 = dict(b); b2['y'] = b['y'].clone(); b2['y'][:] = 0.0   # y enters only through the latent targets
    m.zero_grad(); l2, _ = m._compute_step_loss(b2)
    assert not torch.allclose(loss, l2)


@pytest.mark.parametrize('freeze', ['none', 'encoder', 'encoder_predictor'])
def test_finetune_phase_and_freeze(freeze):
    m = make_model(pretrain_steps=2, finetune_freeze=freeze, jepa_weight=0.5).train()
    b = make_batch()
    for i in range(2):                       # two pretraining steps
        assert m._in_pretrain()
        m.zero_grad(); loss, _ = m._compute_step_loss(b); loss.backward()
        m.on_train_batch_end(None, b, i)
    assert not m._in_pretrain() and int(m.jepa_step) == 2
    t0 = [p.clone() for p in m.target_encoder.parameters()]
    m.zero_grad(); loss, _ = m._compute_step_loss(b); loss.backward()
    assert any(_grads(m.decoder.parameters())), 'decoder not trained in fine-tuning'
    enc, pred = any(_grads(m.encoder.parameters())), any(_grads(m._predictor_params()))
    assert enc == (freeze == 'none')
    assert pred == (freeze != 'encoder_predictor')
    m.on_train_batch_end(None, b, 2)
    ema_moved = any(not torch.equal(a, p) for a, p in zip(t0, m.target_encoder.parameters()))
    assert ema_moved == (freeze == 'none')


def test_pretrain_checkpoint_state():
    """the step counter is saved with the weights (resume keeps the phase)"""
    m = make_model(pretrain_steps=5)
    m.jepa_step += 3
    m2 = make_model(pretrain_steps=5)
    m2.load_state_dict(m.state_dict())
    assert int(m2.jepa_step) == 3


##---------------------------------------------------------------- masked pretraining (pretrain_task masked / both)
def test_default_has_no_mask_modules():
    """pretrain_task='forecast' (default) keeps the v1.10 state dict: old checkpoints still load"""
    m = make_model()
    assert not any(k.startswith('mask_') for k in m.state_dict())


def test_encoder_keep_ignores_hidden_patches():
    """the context encoder of the masked task sees only the kept patches"""
    m = make_model(pretrain_task='masked', pretrain_steps=2).eval()
    b = make_batch()
    keep = torch.tensor([[0, 2, 3, 4]]*B)
    f = m._prepare(b)
    s1 = m.encoder(f['obs_past'], f['kcat_past'], f['pcat_past'], keep=keep)
    b2 = dict(b); xp = b['x_num_past'].clone(); xp[:, P:2*P] += 10.0; b2['x_num_past'] = xp   # patch 1 is hidden
    cp = b['x_cat_past'].clone(); cp[:, P:2*P] = (cp[:, P:2*P]+1) % 3; b2['x_cat_past'] = cp
    f2 = m._prepare(b2)
    assert torch.equal(s1, m.encoder(f2['obs_past'], f2['kcat_past'], f2['pcat_past'], keep=keep))
    xp3 = b['x_num_past'].clone(); xp3[:, 2*P:3*P] += 10.0; b3 = dict(b); b3['x_num_past'] = xp3   # patch 2 is kept
    f3 = m._prepare(b3)
    assert not torch.equal(s1, m.encoder(f3['obs_past'], f3['kcat_past'], f3['pcat_past'], keep=keep))


@pytest.mark.parametrize('task', ['masked', 'both'])
def test_masked_pretrain_grads(task):
    m = make_model(pretrain_task=task, pretrain_steps=2, mask_ratio=0.4).train()
    b = make_batch()
    torch.manual_seed(3); loss, _ = m._compute_step_loss(b); loss.backward()
    assert not any(_grads(m.decoder.parameters())), 'decoder trained during pretraining'
    assert any(_grads(m.encoder.parameters())) and any(_grads(m.mask_predictor.parameters()))
    assert any(_grads(m.act_proj.parameters())), 'actions not used by the mask queries'
    assert any(_grads(m.predictor.parameters())) == (task == 'both')
    b2 = dict(b); b2['y'] = b['y']*0.0                       # y enters through the EMA targets of the hidden patches
    m.zero_grad(); torch.manual_seed(3); l2, _ = m._compute_step_loss(b2)
    assert not torch.allclose(loss, l2)


def test_masked_then_finetune():
    """after the pretraining the mask predictor is no longer trained, the downstream path is"""
    m = make_model(pretrain_task='masked', pretrain_steps=1, finetune_freeze='encoder', jepa_weight=0.0).train()
    b = make_batch()
    m.zero_grad(); loss, _ = m._compute_step_loss(b); loss.backward(); m.on_train_batch_end(None, b, 0)
    m.zero_grad(); loss, _ = m._compute_step_loss(b); loss.backward()
    assert not any(_grads(m.mask_predictor.parameters()))
    assert not any(_grads(m.encoder.parameters()))
    assert any(_grads(m.decoder.parameters())) and any(_grads(m.predictor.parameters()))


def test_forward_ignores_y_masked_model():
    m = make_model(pretrain_task='both', pretrain_steps=2).eval()
    b = make_batch()
    out1 = m(b)
    b2 = dict(b); del b2['y']
    assert torch.equal(out1, m(b2))


def test_ema_schedule():
    """ema_decay_end: momentum ema_decay -> ema_decay_end over the pretraining (1.0 = the target stops moving)"""
    m = make_model(pretrain_task='masked', pretrain_steps=2, ema_decay=0.5, ema_decay_end=1.0).train()
    b = make_batch()
    moved = []
    for i in range(2):
        t0 = [p.clone() for p in m.target_encoder.parameters()]
        m.zero_grad(); loss, _ = m._compute_step_loss(b); loss.backward()
        with torch.no_grad():
            for p in m.encoder.parameters():
                if p.grad is not None:
                    p -= 0.1*p.grad
        m.on_train_batch_end(None, b, i)
        moved.append(any(not torch.equal(a, p) for a, p in zip(t0, m.target_encoder.parameters())))
    assert moved == [True, False]


##---------------------------------------------------------------- SIGReg targets (LeJEPA) and physical anchor (Phys-JEPA)
def test_sigreg_statistic():
    """SIGReg is small for an isotropic Gaussian, large for collapsed or anisotropic embeddings"""
    from dsipts.models.JEPA import _sigreg
    torch.manual_seed(0)
    g = _sigreg(torch.randn(2000, 32), 64)
    assert g < 0.01
    assert _sigreg(torch.zeros(2000, 32)+0.5, 64) > 10*g
    assert _sigreg(torch.randn(2000, 32)*torch.linspace(0.05, 3, 32), 64) > 10*g


@pytest.mark.parametrize('pre', [0, 2])
def test_sigreg_grads_no_ema(pre):
    """sigreg: gradient through both sides of the latent loss, the EMA copy never moves"""
    m = make_model(latent_target='sigreg', sigreg_weight=0.1, jepa_weight=0.5, pretrain_steps=pre).train()
    b = make_batch()
    t0 = [p.clone() for p in m.target_encoder.parameters()]
    loss, _ = m._compute_step_loss(b); loss.backward()
    assert any(_grads(m.encoder.parameters())) and any(_grads(m._predictor_params()))
    assert all(p.grad is None for p in m.target_encoder.parameters())
    with torch.no_grad():
        for p in m.encoder.parameters():
            p.add_(0.01)
    m.on_train_batch_end(None, b, 0)
    assert all(torch.equal(a, p) for a, p in zip(t0, m.target_encoder.parameters()))
    ##the target side carries gradient: with the predictor frozen out of the loss the encoder still learns
    T = m._target_states(b, m._prepare(b))
    assert T.requires_grad


def test_sigreg_masked_pretrain():
    m = make_model(latent_target='sigreg', pretrain_task='both', pretrain_steps=2).train()
    loss, _ = m._compute_step_loss(make_batch()); loss.backward()
    assert torch.isfinite(loss) and any(_grads(m.mask_predictor.parameters()))
    assert not any(_grads(m.decoder.parameters()))


def test_default_has_no_anchor():
    assert not any(k.startswith('anchor_') for k in make_model().state_dict())


@pytest.mark.parametrize('rollout', ['causal', 'recurrent'])
def test_anchor_loss(rollout):
    """the anchor trains encoder, predictor and head with jepa_weight 0; only the first anchor_dims are read; masks"""
    m = make_model(rollout, jepa_weight=0.0, anchor_weight=1.0, anchor_dims=8).train()
    b = make_batch()
    loss, _ = m._compute_step_loss(b); loss.backward()
    assert any(_grads(m.anchor_head.parameters())) and any(_grads(m.encoder.parameters()))
    assert m.anchor_head.weight.shape[1] == 8
    f = m._prepare(b)
    s, z = m._predict_latents(f, with_past=True)
    a1 = m._anchor_loss(b, f, s, z)
    s2, z2 = s.clone(), z.clone(); s2[..., 8:] += 5.0; z2[..., 8:] += 5.0
    assert torch.allclose(a1, m._anchor_loss(b, f, s2, z2)), 'anchor reads beyond anchor_dims'
    assert not torch.allclose(a1, m._anchor_loss(dict(b, y=b['y']+3.0), f, s, z)), 'future y not in the anchor'
    ##the padded future steps (H=20, n_f*P=24) and the absent future past-only covariates are masked out
    m.eval()
    assert torch.equal(m(b), m(dict(b, y=b['y']*0)))


def test_anchor_off_when_probe():
    """encoder_predictor frozen: no latent term, plain y loss (anchor has nothing to train)"""
    m = make_model(pretrain_steps=1, finetune_freeze='encoder_predictor', anchor_weight=1.0, jepa_weight=0.0).train()
    b = make_batch()
    m.zero_grad(); loss, _ = m._compute_step_loss(b); loss.backward(); m.on_train_batch_end(None, b, 0)
    m.zero_grad(); loss, y_hat = m._compute_step_loss(b)
    assert torch.allclose(loss, m.compute_loss(b, y_hat))


def test_predictor_non_causal_sees_all_actions():
    """predictor_causal=False: changing the covariates of the LAST patch changes the forecast of the earlier ones too,
    and forward still never reads y"""
    m = make_model(predictor_causal=False).eval()
    b = make_batch()
    out1 = m(b)
    k = (H+P-1)//P - 1
    b2 = dict(b); xf = b['x_num_future'].clone(); xf[:, k*P:] += 5.0; b2['x_num_future'] = xf
    assert not torch.allclose(out1[:, :k*P], m(b2)[:, :k*P])
    b3 = dict(b); del b3['y']
    assert torch.equal(out1, m(b3))


def test_full_context_tokens():
    """n_context_tokens above the number of past patches = the predictor attends to every past state"""
    m = make_model(n_context_tokens=1000)
    assert m.n_ctx == m.n_p
    assert m(make_batch()).shape == (B, H, 1, 3)


@pytest.mark.parametrize('mb', [2, 3])
def test_mask_block_contiguous(mb, monkeypatch):
    """mask_block>1: the hidden past patches form runs of contiguous patches, n_hide of them"""
    Lb = 120                                                  # 15 past patches
    torch.manual_seed(0)
    m = JEPA(verbose=False, past_steps=Lb, future_steps=H, past_channels=1, future_channels=0, out_channels=1,
             embs_past=[], embs_fut=[], quantiles=[], patch_len=P, d_model=16, n_head=2, d_ff=32, n_layer_encoder=1, n_layer_predictor=1,
             pretrain_task='masked', pretrain_steps=1, mask_ratio=0.4, mask_block=mb).train()
    b = {'x_num_past': torch.randn(B, Lb, 1), 'y': torch.randn(B, H, 1), 'idx_target': torch.tensor([[0]]*B)}
    seen = {}
    orig = m.encoder.forward
    def spy(*a, keep=None, **kw):
        seen['keep'] = keep
        return orig(*a, keep=keep, **kw)
    monkeypatch.setattr(m.encoder, 'forward', spy)
    n_p = m.n_p
    n_hide = round(0.4*n_p)
    for seed in range(20):
        torch.manual_seed(seed)
        m._masked_loss(b, m._prepare(b))
        vis = seen['keep']
        assert vis.shape[1] == n_p-n_hide
        for row in vis.tolist():
            hid = sorted(set(range(n_p))-set(row))
            runs, cur = [], 1
            for a, c in zip(hid, hid[1:]):
                if c == a+1: cur += 1
                else: runs.append(cur); cur = 1
            runs.append(cur)
            ##at most one block is cut short by n_hide, plus the two edge blocks cut by the offset
            assert sum(r < mb for r in runs) <= 3, (row, runs)
