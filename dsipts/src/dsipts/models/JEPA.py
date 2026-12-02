## JEPA-AC: action-conditioned Joint Embedding Predictive Architecture for forecasting with known future covariates.
##
## The known-future covariates play the role of the ACTIONS of an action-conditioned world model (V-JEPA 2-AC style):
##   state encoder E (causal over patches)  : s_k = E(o_1..o_k), o_k = observations of patch k
##   predictor F (causal, one shot)         : z_hat_h = F(context states, a_1..a_h), a_h = known covariates of patch h
##   decoder D                              : y_hat (patch h) = D(z_hat_h)
## Training: loss(y_hat, y) + jepa_weight * smooth_l1(z_hat_h, sg(LN(E_ema(o_1..o_{past}, o_{past+1}..o_{past+h}))))
##
## Data leakage guarantees (tested in tests/test_jepa.py):
##   - forward() (used by validation and inference) never reads batch['y']: the future observations only enter the
##     EMA target encoder, inside _compute_step_loss, in training mode;
##   - predictor and state encoder are causal over patches: z_hat_h depends on the past and on a_<=h only;
##   - the normalisation / anchoring of the targets uses the PAST window only (last value, or mean/std);
##   - the model refuses a target among the future variables (idx_target_future) and shifted future windows.

import copy
from typing import List, Union

import torch
from torch import nn
import torch.nn.functional as F

try:
    import lightning.pytorch as pl
    from .base_v2 import Base
    OLD_PL = False
except:
    import pytorch_lightning as pl
    if pl.__version__>='2.0.0':
        from .base_v2 import Base
        OLD_PL = False
    else:
        from .base import Base
        OLD_PL = True
from ..data_structure.utils import beauty_string
from .utils import get_scope


def _causal_mask(n:int, device)->torch.Tensor:
    return torch.triu(torch.full((n, n), float('-inf'), device=device), diagonal=1)


def _patchify(x:torch.Tensor, P:int)->torch.Tensor:
    """(B, T, F) -> (B, T//P, P*F), T multiple of P"""
    B, T, Fd = x.shape
    return x.reshape(B, T//P, P*Fd)


class _Transformer(nn.Module):
    def __init__(self, d_model:int, n_head:int, d_ff:int, n_layer:int, dropout:float):
        super().__init__()
        layer = nn.TransformerEncoderLayer(d_model, n_head, d_ff, dropout, batch_first=True, norm_first=True,
                                           activation='gelu')
        self.net = nn.TransformerEncoder(layer, n_layer, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x:torch.Tensor, causal:bool=True)->torch.Tensor:
        mask = _causal_mask(x.shape[1], x.device) if causal else None
        return self.norm(self.net(x, mask=mask, is_causal=causal))


class _StateEncoder(nn.Module):
    """Observation patches -> causal latent states. Holds its own categorical embeddings so that the EMA copy is a
    complete copy of the observation pathway."""
    def __init__(self, n_num:int, known_cards:List[int], past_only_cards:List[int], emb_dim:int, patch_len:int,
                 n_patches:int, d_model:int, n_head:int, d_ff:int, n_layer:int, dropout:float):
        super().__init__()
        self.patch_len = patch_len
        ##+2: codes 0..card (card = OrdinalEncoder unknown_value) and card+1 = not available (pad / absent in past)
        self.known_emb = nn.ModuleList([nn.Embedding(c+2, emb_dim) for c in known_cards])
        self.past_only_emb = nn.ModuleList([nn.Embedding(c+2, emb_dim) for c in past_only_cards])
        n_step = n_num + (emb_dim if len(known_cards)>0 else 0) + (emb_dim if len(past_only_cards)>0 else 0)
        self.proj = nn.Linear(patch_len*n_step, d_model)
        self.pos = nn.Parameter(torch.randn(1, n_patches, d_model)*0.02)
        self.tr = _Transformer(d_model, n_head, d_ff, n_layer, dropout)

    def forward(self, num:torch.Tensor, kcat:Union[torch.Tensor,None], pcat:Union[torch.Tensor,None])->torch.Tensor:
        feats = [num]
        if len(self.known_emb)>0:
            feats.append(sum(emb(kcat[:, :, j]) for j, emb in enumerate(self.known_emb)))
        if len(self.past_only_emb)>0:
            feats.append(sum(emb(pcat[:, :, j]) for j, emb in enumerate(self.past_only_emb)))
        tok = self.proj(_patchify(torch.cat(feats, -1), self.patch_len))
        tok = tok + self.pos[:, :tok.shape[1]]
        return self.tr(tok, causal=True)


class JEPA(Base):
    handle_multivariate = True
    handle_future_covariates = True
    handle_categorical_variables = True
    handle_quantile_loss = True
    description = get_scope(handle_multivariate,handle_future_covariates,handle_categorical_variables,handle_quantile_loss)
    description += '\n JEPA-AC: latent world model, known future covariates are the actions driving the latent state'

    def __init__(self,
                 patch_len:int=16,
                 d_model:int=128,
                 n_head:int=4,
                 d_ff:int=256,
                 n_layer_encoder:int=2,
                 n_layer_predictor:int=2,
                 dropout_rate:float=0.1,
                 n_context_tokens:int=4,
                 rollout:str='causal',
                 jepa_weight:float=1.0,
                 var_weight:float=0.0,
                 ema_decay:float=0.996,
                 normalization:str='last',
                 revin_eps:float=1e-5,
                 future_num_in_past:Union[List[int],None]=None,
                 future_cat_in_past:Union[List[int],None]=None,
                 **kwargs)->None:
        """Action-conditioned JEPA forecaster.

        Variables are split, through the index maps below, into
          - observations: targets, known-future covariates (their past values) and past-only covariates;
          - actions: the known-future covariates (numerical + categorical) of each future patch.
        A causal state encoder turns the past patches into latent states; the predictor gets the last
        `n_context_tokens` states plus one action token per future patch and, with a causal mask, predicts the
        latent state of each future patch; a decoder maps it to the forecast of that patch. During training the
        predicted states are regressed onto the states that an EMA copy of the encoder computes on the TRUE future
        observations (stop-gradient), on top of the usual DSIPTS loss on y.

        Args:
            patch_len (int): patch length. past_steps is left-padded and future_steps right-padded to a multiple of
                it (padding is flagged as not valid).
            d_model (int): latent size.
            n_head (int): attention heads.
            d_ff (int): feed-forward size (transformers, recurrent step, decoder).
            n_layer_encoder (int): layers of the state encoder.
            n_layer_predictor (int): layers of the predictor (rollout='causal').
            dropout_rate (float): dropout.
            n_context_tokens (int): how many of the last past states the predictor attends to.
            rollout (str): 'causal' = one-shot causal transformer over [context, a_1..a_H] (default);
                'recurrent' = z_h = z_{h-1} + f(z_{h-1}, a_h), starting from the last past state.
            jepa_weight (float): weight of the latent prediction loss. 0 = same network trained on y only (ablation).
            var_weight (float): weight of a VICReg-style variance hinge on the predicted states (anti-collapse), 0 = off.
            ema_decay (float): momentum of the EMA target encoder.
            normalization (str): how the targets enter and leave the network, always with PAST-only statistics.
                'last' (default) = inputs as they come (the current level is kept), output anchored on the last
                observed value: y_hat = y_last + D(z), so the untrained model is persistence;
                'none' = inputs and output as they come;
                'revin' = per-window instance normalisation (past mean / std), inverted on the output.
            revin_eps (float): added to the instance variance (normalization='revin').
            future_num_in_past (List[int], optional): for each future numerical variable, its index among the past
                variables (-1 if it is not a past variable). Built from the variable NAMES by bash_examples/train.py.
                Without it the past values of the known covariates are treated as past-only covariates.
            future_cat_in_past (List[int], optional): same for the categorical variables.
        """
        super().__init__(**kwargs)
        self.save_hyperparameters(logger=False)
        assert rollout in ('causal','recurrent'), f'rollout must be causal or recurrent, got {rollout}'
        assert self.n_classes==0, 'JEPA does not support classification'
        assert self.buffer is None, 'JEPA does not support continual_learning'

        P = patch_len
        self.patch_len = P
        self.d_model = d_model
        self.rollout = rollout
        self.jepa_weight = jepa_weight
        self.var_weight = var_weight
        self.ema_decay = ema_decay
        assert normalization in ('last','none','revin'), f'normalization must be last, none or revin, got {normalization}'
        self.normalization = normalization
        self.revin_eps = revin_eps
        self.pad_past = (-self.past_steps) % P
        self.pad_fut = (-self.future_steps) % P
        self.n_p = (self.past_steps+self.pad_past)//P
        self.n_f = (self.future_steps+self.pad_fut)//P
        self.n_ctx = max(1, min(n_context_tokens, self.n_p))

        Cf = self.future_channels
        Kf = len(self.embs_fut or [])
        Kp = len(self.embs_past or [])
        Ct = self.out_channels
        if Cf>0 and future_num_in_past is None:
            beauty_string('JEPA: future_num_in_past not given, the past values of the known covariates are used as past-only covariates','info',True)
        if Kf>0 and future_cat_in_past is None:
            beauty_string('JEPA: future_cat_in_past not given, the past values of the known categorical covariates are used as past-only covariates','info',True)
        self.fnp = [int(i) for i in future_num_in_past] if future_num_in_past is not None else [-1]*Cf
        self.fcp = [int(i) for i in future_cat_in_past] if future_cat_in_past is not None else [-1]*Kf
        assert len(self.fnp)==Cf, f'future_num_in_past has {len(self.fnp)} entries, expected {Cf}'
        assert len(self.fcp)==Kf, f'future_cat_in_past has {len(self.fcp)} entries, expected {Kf}'
        shared_num = sorted(set(i for i in self.fnp if i>=0))
        ##the targets must be past variables (check_past=True): the past-only numerical are the remaining columns
        self.n_po_num = self.past_channels - Ct - len(shared_num)
        assert self.n_po_num>=0, 'JEPA: the targets must be among the past variables (load_signal(..., check_past=True))'
        self.po_cat = [i for i in range(Kp) if i not in set(self.fcp)]
        self.known_cards = [int(c) for c in (self.embs_fut or [])]
        self.po_cards = [int(self.embs_past[i]) for i in self.po_cat]

        ##observation features per step: targets | known num | known num available | past-only num | past-only
        ##available | valid (not padding)
        n_obs_num = Ct + 2*Cf + self.n_po_num + 2
        enc_args = dict(n_num=n_obs_num, known_cards=self.known_cards, past_only_cards=self.po_cards,
                        emb_dim=self.emb_dim, patch_len=P, n_patches=self.n_p+self.n_f, d_model=d_model,
                        n_head=n_head, d_ff=d_ff, n_layer=n_layer_encoder, dropout=dropout_rate)
        self.encoder = _StateEncoder(**enc_args)
        self.target_encoder = copy.deepcopy(self.encoder)
        for p in self.target_encoder.parameters():
            p.requires_grad_(False)

        ##actions: known num | known cat embedding | valid
        self.act_emb = nn.ModuleList([nn.Embedding(c+2, self.emb_dim) for c in self.known_cards])
        n_act = Cf + (self.emb_dim if Kf>0 else 0) + 1
        self.act_proj = nn.Linear(P*n_act, d_model)
        if rollout=='causal':
            self.ctx_proj = nn.Linear(d_model, d_model)
            self.pred_pos = nn.Parameter(torch.randn(1, self.n_ctx+self.n_f, d_model)*0.02)
            self.predictor = _Transformer(d_model, n_head, d_ff, n_layer_predictor, dropout_rate)
        else:
            self.step = nn.Sequential(nn.Linear(2*d_model, d_ff), nn.GELU(), nn.Dropout(dropout_rate),
                                      nn.Linear(d_ff, d_model))
            self.step_norm = nn.LayerNorm(d_model)

        self.decoder = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Dropout(dropout_rate),
                                     nn.Linear(d_ff, P*Ct*self.mul))
        if normalization=='last':
            ##zero output layer: the untrained model is exactly persistence, training learns the deviation from it
            nn.init.zeros_(self.decoder[-1].weight)
            nn.init.zeros_(self.decoder[-1].bias)

    def can_be_compiled(self):
        return False

    ##------------------------------------------------------------------------------------------------------------
    def _prepare(self, batch:dict)->dict:
        """Inputs of the network, built WITHOUT batch['y']."""
        assert 'idx_target_future' not in batch, 'JEPA: a target is among the future variables (data leakage), remove it from future_variables'
        dev = self.device
        xp = batch['x_num_past'].to(dev).float()
        B, L, _ = xp.shape
        H, P = self.future_steps, self.patch_len
        Cf, Kf = self.future_channels, len(self.known_cards)
        assert L==self.past_steps, f'JEPA: past window of length {L}, expected {self.past_steps}'
        assert 'idx_target' in batch, 'JEPA: the targets must be among the past variables (check_past=True)'
        idx_t = torch.as_tensor(batch['idx_target'])
        idx_t = [int(i) for i in (idx_t[0] if idx_t.dim()>1 else idx_t).tolist()]
        assert len(idx_t)==self.out_channels, 'JEPA: every target must be a past variable (check_past=True)'
        assert not (set(idx_t) & set(self.fnp)), 'JEPA: a known future variable is mapped onto a target (data leakage)'
        po_num = [i for i in range(xp.shape[2]) if i not in set(idx_t) and i not in set(self.fnp)]
        assert len(po_num)==self.n_po_num, f'JEPA: {len(po_num)} past-only numerical variables, expected {self.n_po_num}'

        ##instance normalisation of the targets, PAST statistics only
        y_past = xp[:, :, idx_t]
        ##loc / scale normalise the target inputs; out_loc / out_scale bring the decoder output back (or anchor it)
        loc = torch.zeros_like(y_past[:, :1])
        scale = torch.ones_like(y_past[:, :1])
        out_loc = out_scale = None
        if self.normalization=='revin':
            loc = y_past.mean(1, keepdim=True)
            scale = torch.sqrt(y_past.var(1, keepdim=True, unbiased=False)+self.revin_eps)
            out_loc, out_scale = loc, scale
        elif self.normalization=='last':
            out_loc = y_past[:, -1:]

        xf = batch.get('x_num_future', None)
        if Cf>0:
            assert xf is not None and xf.shape[1]==H, f'JEPA: future covariates must cover exactly future_steps={H} steps (shift=0)'
            xf = xf.to(dev).float()
        cp = batch.get('x_cat_past', None)
        cp = cp.to(dev).long() if cp is not None else None
        cf = batch.get('x_cat_future', None)
        if Kf>0:
            assert cf is not None and cf.shape[1]==H, f'JEPA: future categorical covariates must cover exactly future_steps={H} steps (shift=0)'
            cf = cf.to(dev).long()

        ones_p = xp.new_ones(B, L, 1)
        ##known numerical: past values when the variable is also a past variable, else 0 + not available
        if Cf>0:
            kn_past = torch.stack([xp[:, :, i] if i>=0 else xp.new_zeros(B, L) for i in self.fnp], -1)
            kn_av = torch.tensor([1.0 if i>=0 else 0.0 for i in self.fnp], device=dev).view(1, 1, Cf).expand(B, L, Cf)
        else:
            kn_past = kn_av = xp.new_zeros(B, L, 0)
        obs_past = torch.cat([(y_past-loc)/scale, kn_past, kn_av, xp[:, :, po_num], ones_p, ones_p], -1)

        def clamp_codes(codes, cards):
            return torch.stack([codes[:, :, j].clamp(0, c) for j, c in enumerate(cards)], -1)
        kcat_past = kcat_fut = pcat_past = None
        if Kf>0:
            na = [c+1 for c in self.known_cards]
            kcat_past = torch.stack([cp[:, :, i].clamp(0, self.known_cards[j]) if i>=0 else torch.full((B, L), na[j], device=dev, dtype=torch.long)
                                     for j, i in enumerate(self.fcp)], -1)
            kcat_fut = clamp_codes(cf, self.known_cards)
        if len(self.po_cat)>0:
            pcat_past = clamp_codes(cp[:, :, self.po_cat], self.po_cards)

        ##left padding of the past (valid=0, categorical = not available)
        if self.pad_past>0:
            obs_past = F.pad(obs_past, (0, 0, self.pad_past, 0))
            if kcat_past is not None:
                kcat_past = torch.cat([torch.tensor([c+1 for c in self.known_cards], device=dev).view(1, 1, -1).expand(B, self.pad_past, -1), kcat_past], 1)
            if pcat_past is not None:
                pcat_past = torch.cat([torch.tensor([c+1 for c in self.po_cards], device=dev).view(1, 1, -1).expand(B, self.pad_past, -1), pcat_past], 1)

        ##actions of the future patches (right padding, valid=0)
        valid_f = xp.new_ones(B, H, 1)
        act = [xf if Cf>0 else xp.new_zeros(B, H, 0)]
        if Kf>0:
            act.append(sum(emb(kcat_fut[:, :, j]) for j, emb in enumerate(self.act_emb)))
        act.append(valid_f)
        act = torch.cat(act, -1)
        if self.pad_fut>0:
            act = F.pad(act, (0, 0, 0, self.pad_fut))
            if kcat_fut is not None:
                kcat_fut = torch.cat([kcat_fut, torch.tensor([c+1 for c in self.known_cards], device=dev).view(1, 1, -1).expand(B, self.pad_fut, -1)], 1)
        return dict(B=B, loc=loc, scale=scale, out_loc=out_loc, out_scale=out_scale, obs_past=obs_past, kcat_past=kcat_past, pcat_past=pcat_past,
                    kcat_fut=kcat_fut, xf=xf, act=_patchify(act, P))

    def _predict_latents(self, f:dict)->torch.Tensor:
        s = self.encoder(f['obs_past'], f['kcat_past'], f['pcat_past'])          # B x n_p x d
        a = self.act_proj(f['act'])                                              # B x n_f x d
        if self.rollout=='causal':
            seq = torch.cat([self.ctx_proj(s[:, -self.n_ctx:]), a], 1) + self.pred_pos
            return self.predictor(seq, causal=True)[:, self.n_ctx:]
        z = s[:, -1]
        out = []
        for h in range(self.n_f):
            z = self.step_norm(z + self.step(torch.cat([z, a[:, h]], -1)))
            out.append(z)
        return torch.stack(out, 1)

    def _decode(self, z:torch.Tensor, f:dict)->torch.Tensor:
        B = f['B']
        res = self.decoder(z).reshape(B, self.n_f*self.patch_len, self.out_channels, self.mul)[:, :self.future_steps]
        if f['out_loc'] is not None or f['out_scale'] is not None:
            res = self.rescale_output(res, loc=f['out_loc'].unsqueeze(-1) if f['out_loc'] is not None else None,
                                      scale=f['out_scale'].unsqueeze(-1) if f['out_scale'] is not None else None)
        return res

    @torch.no_grad()
    def _target_latents(self, batch:dict, f:dict)->torch.Tensor:
        """EMA-encoder states of the future patches computed on the TRUE future observations. Training only."""
        B, H = f['B'], self.future_steps
        Cf = self.future_channels
        y = batch['y'].to(self.device).float()
        yf = (y-f['loc'])/f['scale']
        kn = f['xf'] if Cf>0 else y.new_zeros(B, H, 0)
        obs_fut = torch.cat([yf, kn, y.new_ones(B, H, Cf), y.new_zeros(B, H, self.n_po_num),
                             y.new_zeros(B, H, 1), y.new_ones(B, H, 1)], -1)
        if self.pad_fut>0:
            obs_fut = F.pad(obs_fut, (0, 0, 0, self.pad_fut))
        obs = torch.cat([f['obs_past'], obs_fut], 1)
        kcat = torch.cat([f['kcat_past'], f['kcat_fut']], 1) if f['kcat_past'] is not None else None
        pcat = None
        if f['pcat_past'] is not None:
            na = torch.tensor([c+1 for c in self.po_cards], device=self.device).view(1, 1, -1)
            pcat = torch.cat([f['pcat_past'], na.expand(B, self.n_f*self.patch_len, -1)], 1)
        s = self.target_encoder(obs, kcat, pcat)[:, self.n_p:]
        return F.layer_norm(s, (self.d_model,))

    ##------------------------------------------------------------------------------------------------------------
    def forward(self, batch:dict)->torch.Tensor:
        f = self._prepare(batch)
        return self._decode(self._predict_latents(f), f)

    def _compute_step_loss(self, batch):
        if not (self.training and torch.is_grad_enabled()) or (self.jepa_weight<=0 and self.var_weight<=0):
            return super()._compute_step_loss(batch)
        f = self._prepare(batch)
        z_hat = self._predict_latents(f)
        y_hat = self._decode(z_hat, f)
        loss = self.compute_loss(batch, y_hat)
        if self.jepa_weight>0:
            lat = F.smooth_l1_loss(z_hat, self._target_latents(batch, f))
            loss = loss + self.jepa_weight*lat
            self.log('train_jepa', lat.detach(), on_step=False, on_epoch=True)
        if self.var_weight>0:
            std = torch.sqrt(z_hat.reshape(-1, self.d_model).var(0)+1e-4)
            loss = loss + self.var_weight*torch.relu(1.0-std).mean()
        return loss, y_hat

    @torch.no_grad()
    def on_train_batch_end(self, outputs, batch, batch_idx):
        if self.jepa_weight<=0:
            return
        m = self.ema_decay
        for pt, po in zip(self.target_encoder.parameters(), self.encoder.parameters()):
            pt.mul_(m).add_(po.detach(), alpha=1.0-m)
