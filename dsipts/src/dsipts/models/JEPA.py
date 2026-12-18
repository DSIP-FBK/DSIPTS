## JEPA-AC: action-conditioned Joint Embedding Predictive Architecture for forecasting with known future covariates.
##
## The known-future covariates play the role of the ACTIONS of an action-conditioned world model (V-JEPA 2-AC style):
##   state encoder E (causal over patches)  : s_k = E(o_1..o_k), o_k = observations of patch k
##   predictor F (causal, one shot)         : z_hat_h = F(context states, a_1..a_h), a_h = known covariates of patch h
##   decoder D                              : y_hat (patch h) = D(z_hat_h)
## Training: loss(y_hat, y) + jepa_weight * smooth_l1(z_hat_h, sg(LN(E_ema(o_1..o_{past}, o_{past+1}..o_{past+h}))))
## Two phases as in the JEPA papers (I-JEPA / V-JEPA: self-supervised pretraining then probe or fine-tune; V-JEPA 2-AC:
## pretrained encoder frozen, action-conditioned predictor trained on top): with pretrain_steps>0 the first
## pretrain_steps optimizer steps use the latent loss ONLY (the y loss never shapes the representation), then the model
## is fine-tuned on y (jepa_weight keeps a latent term), optionally freezing the encoder (and the predictor = probe).
## pretrain_task='masked' replaces the latent forecast with I-JEPA masked prediction over the whole window: a random
## mask_ratio of the past patches plus all the future patches are hidden, the encoder sees only the visible past
## patches, a separate bidirectional mask predictor (mask token + position + the patch's known covariates) predicts
## the EMA states of the hidden ones (mask_block>1: contiguous blocks of patches instead of scattered ones).
## 'both' = masked + latent forecast. The mask predictor is used only in pretraining.
## latent_target='sigreg' (LeJEPA, Balestriero & LeCun 2025): no EMA and no stop-gradient, the targets are the states of
## the online encoder on the true window and SIGReg pulls the encoder states toward an isotropic Gaussian (anti-collapse).
## anchor_weight>0 (Phys-JEPA style): the first anchor_dims of every state (past encoder states and predicted future
## states) decode LINEARLY the observations of their patch, a 'physical' subspace next to a free residual.
##
## Data leakage guarantees (tested in tests/test_jepa.py):
##   - forward() (used by validation and inference) never reads batch['y']: the future observations only enter the
##     EMA target encoder, inside _compute_step_loss, in training mode;
##   - the state encoder is causal over patches; the predictor too by default (z_hat_h depends on the past and on
##     a_<=h only), with predictor_causal=False it sees all the future actions (known covariates, not y: no leakage);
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


def _sigreg(z:torch.Tensor, n_slices:int, n_t:int=17)->torch.Tensor:
    """SIGReg (LeJEPA): Epps-Pulley distance between the empirical characteristic function of random 1-D projections
    of z (N x D) and the one of N(0, 1), weighted by the Gaussian window, averaged over the projections. NOT multiplied
    by N (the test statistic is), so the weight does not depend on the batch size."""
    A = torch.randn(z.shape[1], n_slices, device=z.device, dtype=z.dtype)
    A = A/A.norm(dim=0, keepdim=True)
    t = torch.linspace(-5.0, 5.0, n_t, device=z.device, dtype=z.dtype)
    phi = torch.exp(-0.5*t**2)
    xt = (z@A).unsqueeze(-1)*t                                   # N x M x T
    err = ((torch.cos(xt).mean(0)-phi)**2+torch.sin(xt).mean(0)**2)*phi
    return torch.trapezoid(err, t, dim=-1).mean()


def _patchify(x:torch.Tensor, P:int)->torch.Tensor:
    """(B, T, F) -> (B, T//P, P*F), T multiple of P"""
    B, T, Fd = x.shape
    return x.reshape(B, T//P, P*Fd)


def _gather(x:torch.Tensor, idx:torch.Tensor)->torch.Tensor:
    """(B, N, D), (B, K) -> (B, K, D)"""
    return torch.gather(x, 1, idx.unsqueeze(-1).expand(-1, -1, x.shape[-1]))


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

    def forward(self, num:torch.Tensor, kcat:Union[torch.Tensor,None], pcat:Union[torch.Tensor,None],
                keep:Union[torch.Tensor,None]=None)->torch.Tensor:
        """keep (B x K, sorted patch indices): encode only these patches, at their own positions (I-JEPA context)"""
        feats = [num]
        if len(self.known_emb)>0:
            feats.append(sum(emb(kcat[:, :, j]) for j, emb in enumerate(self.known_emb)))
        if len(self.past_only_emb)>0:
            feats.append(sum(emb(pcat[:, :, j]) for j, emb in enumerate(self.past_only_emb)))
        tok = self.proj(_patchify(torch.cat(feats, -1), self.patch_len))
        tok = tok + self.pos[:, :tok.shape[1]]
        if keep is not None:
            tok = _gather(tok, keep)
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
                 predictor_causal:bool=True,
                 jepa_weight:float=1.0,
                 var_weight:float=0.0,
                 ema_decay:float=0.996,
                 pretrain_steps:int=0,
                 finetune_freeze:str='none',
                 pretrain_task:str='forecast',
                 mask_ratio:float=0.4,
                 mask_block:int=1,
                 ema_decay_end:Union[float,None]=None,
                 latent_target:str='ema',
                 sigreg_weight:float=0.05,
                 sigreg_slices:int=64,
                 anchor_weight:float=0.0,
                 anchor_dims:int=0,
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
                With rollout='causal' and n_context_tokens >= the number of past patches the predictor attends to
                every past state.
            predictor_causal (bool): rollout='causal' only. True (default) = causal mask over [context, a_1..a_H];
                False = bidirectional attention, every future patch sees the actions (known covariates) of ALL the
                future patches. No leakage (y never enters forward), but z_hat_h is no longer causal in a.
            jepa_weight (float): weight of the latent prediction loss. 0 = same network trained on y only (ablation).
            var_weight (float): weight of a VICReg-style variance hinge on the predicted states (anti-collapse), 0 = off.
            ema_decay (float): momentum of the EMA target encoder.
            pretrain_steps (int): optimizer steps of self-supervised pretraining (latent loss + var_weight term only,
                the decoder is not trained) before the fine-tuning on y. 0 = joint training from the start. NB the
                validation metric (loss on y) does not improve while pretraining, so the EarlyStopping patience (in
                epochs) must exceed the pretraining epochs.
            finetune_freeze (str): what stays frozen after pretraining: 'none' (full fine-tune), 'encoder' (train
                predictor + decoder), 'encoder_predictor' (train only the decoder, i.e. a probe of the latent states).
            pretrain_task (str): self-supervised task of the pretraining. 'forecast' (default) = predict the EMA
                states of the future patches from the past (the downstream task in latent space); 'masked' = I-JEPA:
                hide a random mask_ratio of the past patches and all the future ones, predict their EMA states from
                the visible past patches with a separate bidirectional mask predictor (dropped after pretraining,
                so the transfer goes through the encoder and the action embeddings); 'both' = sum of the two.
                The latent loss is used in pretraining whatever jepa_weight is.
            mask_ratio (float): fraction of the past patches hidden at each pretraining step (pretrain_task
                masked / both); at least one past patch stays visible.
            mask_block (int): masked pretraining, length in patches of the hidden blocks. 1 (default) = scattered
                random patches; >1 = contiguous blocks of mask_block patches (random offset, the last block may be
                shorter), so that a hidden patch cannot be interpolated from its neighbours.
            ema_decay_end (float, optional): if given (and pretrain_steps>0), the EMA momentum grows linearly from
                ema_decay to ema_decay_end over the pretraining and stays there (I-JEPA uses 0.996 -> 1.0).
            latent_target (str): how the latent targets are built and collapse is prevented. 'ema' (default) = EMA
                copy of the encoder, stop-gradient, layer-normalised targets; 'sigreg' = LeJEPA: targets from the
                online encoder itself (gradient flows through both sides, no EMA update) plus sigreg_weight * SIGReg on
                all the target states (past + future patches).
            sigreg_weight (float): weight of SIGReg (latent_target='sigreg'), only when a latent loss is active.
            sigreg_slices (int): random 1-D projections per SIGReg evaluation.
            anchor_weight (float): weight of the physical anchor (Phys-JEPA style), 0 = off. The first anchor_dims
                of each state decode linearly (one shared head) the observations of the same patch, MSE: past
                encoder states -> targets, known covariates (where they are past variables) and past-only
                covariates; predicted future states -> targets and known covariates (the future values of the
                past-only covariates are not in the batch). Active whenever the encoder or the predictor is
                trained, in pretraining too (it reads the future y, as the JEPA targets do).
            anchor_dims (int): size of the physical subspace, 0 = d_model//4.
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
        self.predictor_causal = bool(predictor_causal)
        if not self.predictor_causal and rollout!='causal':
            beauty_string('JEPA: predictor_causal=False has no effect with rollout=recurrent','info',True)
        self.jepa_weight = jepa_weight
        self.var_weight = var_weight
        self.ema_decay = ema_decay
        assert finetune_freeze in ('none','encoder','encoder_predictor'), f'finetune_freeze must be none, encoder or encoder_predictor, got {finetune_freeze}'
        self.pretrain_steps = int(pretrain_steps)
        self.finetune_freeze = finetune_freeze
        assert pretrain_task in ('forecast','masked','both'), f'pretrain_task must be forecast, masked or both, got {pretrain_task}'
        assert 0.0<=mask_ratio<1.0, f'mask_ratio must be in [0, 1), got {mask_ratio}'
        self.pretrain_task = pretrain_task
        self.mask_ratio = mask_ratio
        assert int(mask_block)>=1, f'mask_block must be >= 1, got {mask_block}'
        self.mask_block = int(mask_block)
        self.ema_decay_end = ema_decay_end
        assert latent_target in ('ema','sigreg'), f'latent_target must be ema or sigreg, got {latent_target}'
        self.latent_target = latent_target
        self.sigreg_weight = sigreg_weight
        self.sigreg_slices = int(sigreg_slices)
        self.anchor_weight = anchor_weight
        self.anchor_dims = int(anchor_dims) if anchor_dims>0 else d_model//4
        assert 0<self.anchor_dims<=d_model, f'anchor_dims must be in (0, d_model], got {self.anchor_dims}'
        if pretrain_task!='forecast' and self.pretrain_steps<=0:
            beauty_string(f'JEPA: pretrain_task={pretrain_task} has no effect without pretrain_steps>0','info',True)
        if finetune_freeze!='none' and self.pretrain_steps<=0:
            beauty_string(f'JEPA: finetune_freeze={finetune_freeze} without pretraining freezes randomly initialised modules','info',True)
        ##optimizer steps done (drives the pretraining -> fine-tuning switch, saved in the checkpoint)
        self.register_buffer('jepa_step', torch.zeros((), dtype=torch.long))
        self._freeze_applied = False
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

        if pretrain_task!='forecast':
            ##masked pretraining only: bidirectional predictor over [visible context states, hidden-patch queries]
            self.mask_token = nn.Parameter(torch.randn(1, 1, d_model)*0.02)
            self.mask_pos = nn.Parameter(torch.randn(1, self.n_p+self.n_f, d_model)*0.02)
            self.mask_ctx_proj = nn.Linear(d_model, d_model)
            self.mask_predictor = _Transformer(d_model, n_head, d_ff, n_layer_predictor, dropout_rate)

        if anchor_weight>0:
            ##physical anchor: targets | known num | past-only num of each step of the patch
            self.anchor_head = nn.Linear(self.anchor_dims, P*(Ct+Cf+self.n_po_num))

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
        act_past = None
        if self.pretrain_task!='forecast':
            ##known covariates of the PAST patches, same layout as the future actions (queries of the mask predictor)
            knv = F.pad(torch.cat([kn_past, ones_p], -1), (0, 0, self.pad_past, 0))
            ap = [knv[:, :, :Cf]]
            if Kf>0:
                ap.append(sum(emb(kcat_past[:, :, j]) for j, emb in enumerate(self.act_emb)))
            ap.append(knv[:, :, Cf:])
            act_past = _patchify(torch.cat(ap, -1), P)
        return dict(B=B, loc=loc, scale=scale, out_loc=out_loc, out_scale=out_scale, obs_past=obs_past, kcat_past=kcat_past, pcat_past=pcat_past,
                    kcat_fut=kcat_fut, xf=xf, act=_patchify(act, P), act_past=act_past)

    def _predict_latents(self, f:dict, with_past:bool=False):
        """predicted states of the future patches (B x n_f x d); with_past: also the past encoder states"""
        s = self.encoder(f['obs_past'], f['kcat_past'], f['pcat_past'])          # B x n_p x d
        a = self.act_proj(f['act'])                                              # B x n_f x d
        if self.rollout=='causal':
            seq = torch.cat([self.ctx_proj(s[:, -self.n_ctx:]), a], 1) + self.pred_pos
            z = self.predictor(seq, causal=self.predictor_causal)[:, self.n_ctx:]
        else:
            z = s[:, -1]
            out = []
            for h in range(self.n_f):
                z = self.step_norm(z + self.step(torch.cat([z, a[:, h]], -1)))
                out.append(z)
            z = torch.stack(out, 1)
        return (s, z) if with_past else z

    def _decode(self, z:torch.Tensor, f:dict)->torch.Tensor:
        B = f['B']
        res = self.decoder(z).reshape(B, self.n_f*self.patch_len, self.out_channels, self.mul)[:, :self.future_steps]
        if f['out_loc'] is not None or f['out_scale'] is not None:
            res = self.rescale_output(res, loc=f['out_loc'].unsqueeze(-1) if f['out_loc'] is not None else None,
                                      scale=f['out_scale'].unsqueeze(-1) if f['out_scale'] is not None else None)
        return res

    def _target_latents(self, batch:dict, f:dict)->torch.Tensor:
        """EMA-encoder states of the future patches computed on the TRUE future observations. Training only."""
        return self._target_states(batch, f)[:, self.n_p:]

    def _target_states(self, batch:dict, f:dict)->torch.Tensor:
        """Target states of ALL the patches (past + true future). Training only. 'ema': EMA encoder, no gradient,
        layer-normalised; 'sigreg': online encoder, with gradient."""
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
        if self.latent_target=='sigreg':
            return self.encoder(obs, kcat, pcat)
        with torch.no_grad():
            return F.layer_norm(self.target_encoder(obs, kcat, pcat), (self.d_model,))

    def _anchor_loss(self, batch:dict, f:dict, s:torch.Tensor, z:torch.Tensor)->torch.Tensor:
        """Physical anchor: the first anchor_dims of each state decode linearly the observations of its patch.
        Training only (reads batch['y'])."""
        B, H, P = f['B'], self.future_steps, self.patch_len
        Ct, Cf, n_po = self.out_channels, self.future_channels, self.n_po_num
        op = f['obs_past']   # targets | known num | known available | past-only num | past-only available | valid
        valid = op[:, :, -1:]
        vals_p = torch.cat([op[:, :, :Ct], op[:, :, Ct:Ct+Cf], op[:, :, Ct+2*Cf:Ct+2*Cf+n_po]], -1)
        m_p = torch.cat([valid.expand(-1, -1, Ct), op[:, :, Ct+Cf:Ct+2*Cf]*valid, valid.expand(-1, -1, n_po)], -1)
        y = batch['y'].to(self.device).float()
        kn = f['xf'] if Cf>0 else y.new_zeros(B, H, 0)
        vals_f = torch.cat([(y-f['loc'])/f['scale'], kn, y.new_zeros(B, H, n_po)], -1)
        m_f = torch.cat([y.new_ones(B, H, Ct+Cf), y.new_zeros(B, H, n_po)], -1)
        if self.pad_fut>0:
            vals_f, m_f = F.pad(vals_f, (0, 0, 0, self.pad_fut)), F.pad(m_f, (0, 0, 0, self.pad_fut))
        tgt = _patchify(torch.cat([vals_p, vals_f], 1), P)
        msk = _patchify(torch.cat([m_p, m_f], 1), P)
        pred = self.anchor_head(torch.cat([s, z], 1)[..., :self.anchor_dims])
        return (((pred-tgt)**2)*msk).sum()/msk.sum().clamp_min(1.0)

    def _masked_loss(self, batch:dict, f:dict, T:Union[torch.Tensor,None]=None)->torch.Tensor:
        """I-JEPA masked prediction: hide mask_ratio of the past patches + all the future patches, predict their EMA
        states from the visible past patches. Training only (reads batch['y'] through the targets)."""
        B, n_p, N = f['B'], self.n_p, self.n_p+self.n_f
        dev = self.device
        n_hide = min(n_p-1, max(1, round(self.mask_ratio*n_p))) if self.mask_ratio>0 else 0
        if self.mask_block>1:
            ##contiguous blocks: patch k is in block (k+off)//mask_block, blocks are hidden in random order, patches in
            ##position order inside a block -> the first n_hide of perm are whole blocks plus one partial block
            k = torch.arange(n_p, device=dev).unsqueeze(0)
            off = torch.randint(0, self.mask_block, (B, 1), device=dev)
            bid = (k+off)//self.mask_block
            rank = torch.rand(B, n_p//self.mask_block+2, device=dev).argsort(1).argsort(1)
            perm = (rank.gather(1, bid)*n_p+k).argsort(1)
        else:
            perm = torch.rand(B, n_p, device=dev).argsort(1)
        vis = perm[:, n_hide:].sort(1).values
        hide = torch.cat([perm[:, :n_hide].sort(1).values, torch.arange(n_p, N, device=dev).expand(B, -1)], 1)
        ctx = self.encoder(f['obs_past'], f['kcat_past'], f['pcat_past'], keep=vis)        # B x K x d
        pos = self.mask_pos.expand(B, -1, -1)
        acts = self.act_proj(torch.cat([f['act_past'], f['act']], 1))                       # B x N x d
        q = self.mask_token + _gather(pos, hide) + _gather(acts, hide)
        x = self.mask_ctx_proj(ctx) + _gather(pos, vis)
        z = self.mask_predictor(torch.cat([x, q], 1), causal=False)[:, vis.shape[1]:]
        if T is None:
            T = self._target_states(batch, f)
        return F.smooth_l1_loss(z, _gather(T, hide))

    ##------------------------------------------------------------------------------------------------------------
    def forward(self, batch:dict)->torch.Tensor:
        f = self._prepare(batch)
        return self._decode(self._predict_latents(f), f)

    def _in_pretrain(self)->bool:
        return int(self.jepa_step) < self.pretrain_steps

    def _predictor_params(self)->list:
        params = list(self.act_emb.parameters())+list(self.act_proj.parameters())
        if self.rollout=='causal':
            params += list(self.ctx_proj.parameters())+[self.pred_pos]+list(self.predictor.parameters())
        else:
            params += list(self.step.parameters())+list(self.step_norm.parameters())
        return params

    def _apply_freeze(self):
        params = list(self.encoder.parameters())
        if self.finetune_freeze=='encoder_predictor':
            params += self._predictor_params()
        for p in params:
            p.requires_grad_(False)
        self._freeze_applied = True
        beauty_string(f'JEPA: pretraining done after {int(self.jepa_step)} steps, fine-tuning on y with frozen {self.finetune_freeze}','info',True)

    def _latent_trainable(self)->bool:
        """True when the latent loss has trainable parameters in the current phase"""
        return self._in_pretrain() or self.finetune_freeze!='encoder_predictor'

    def _compute_step_loss(self, batch):
        if not (self.training and torch.is_grad_enabled()):
            return super()._compute_step_loss(batch)
        pre = self._in_pretrain()
        if (not pre) and self.finetune_freeze!='none' and not self._freeze_applied:
            self._apply_freeze()
        if pre:
            lat_w = 1.0 if self.pretrain_task!='masked' else 0.0
        else:
            lat_w = self.jepa_weight if self._latent_trainable() else 0.0
        var_w = self.var_weight if self._latent_trainable() else 0.0
        anc_w = self.anchor_weight if self._latent_trainable() else 0.0
        msk_on = pre and self.pretrain_task!='forecast'
        if (not pre) and lat_w<=0 and var_w<=0 and anc_w<=0:
            return super()._compute_step_loss(batch)
        f = self._prepare(batch)
        s, z_hat = self._predict_latents(f, with_past=True)
        y_hat = self._decode(z_hat, f)
        ##pretraining: latent loss only, the decoder (and the y loss) does not shape the representation
        loss = z_hat.new_zeros(()) if pre else self.compute_loss(batch, y_hat)
        T = self._target_states(batch, f) if (lat_w>0 or msk_on) else None
        if lat_w>0:
            lat = F.smooth_l1_loss(z_hat, T[:, self.n_p:])
            loss = loss + lat_w*lat
            self.log('train_jepa', lat.detach(), on_step=False, on_epoch=True)
        if msk_on:
            msk = self._masked_loss(batch, f, T)
            loss = loss + msk
            self.log('train_mask', msk.detach(), on_step=False, on_epoch=True)
        if T is not None and self.latent_target=='sigreg' and self.sigreg_weight>0:
            sr = _sigreg(T.reshape(-1, self.d_model), self.sigreg_slices)
            loss = loss + self.sigreg_weight*sr
            self.log('train_sigreg', sr.detach(), on_step=False, on_epoch=True)
        if anc_w>0:
            anc = self._anchor_loss(batch, f, s, z_hat)
            loss = loss + anc_w*anc
            self.log('train_anchor', anc.detach(), on_step=False, on_epoch=True)
        if var_w>0:
            std = torch.sqrt(z_hat.reshape(-1, self.d_model).var(0)+1e-4)
            loss = loss + var_w*torch.relu(1.0-std).mean()
        return loss, y_hat

    def validation_step(self, batch, batch_idx):
        out = super().validation_step(batch, batch_idx)
        if self.pretrain_steps>0 or self.jepa_weight>0:
            ##monitoring only (selection stays on the y loss): latent error of the predictor on validation
            f = self._prepare(batch)
            lat = F.smooth_l1_loss(self._predict_latents(f), self._target_latents(batch, f))
            self.log('val_jepa', lat.detach(), on_step=False, on_epoch=True, sync_dist=True)
            if self.pretrain_steps>0 and self.pretrain_task!='forecast':
                self.log('val_mask', self._masked_loss(batch, f).detach(), on_step=False, on_epoch=True, sync_dist=True)
        return out

    def on_train_start(self):
        if self.pretrain_steps<=0 or self.trainer is None:
            return
        n = getattr(self.trainer, 'num_training_batches', None)
        if isinstance(n, (int, float)) and n not in (0, float('inf')):
            ep = self.pretrain_steps/n
            beauty_string(f'JEPA: {self.pretrain_steps} pretraining steps = {ep:.1f} epochs; the y validation loss is flat meanwhile, keep the EarlyStopping patience above it','info',True)
            for cb in getattr(self.trainer, 'callbacks', []):
                if cb.__class__.__name__=='EarlyStopping' and getattr(cb, 'patience', 1e9) <= ep:
                    beauty_string(f'JEPA WARNING: EarlyStopping patience {cb.patience} <= pretraining epochs {ep:.1f}: training may stop before the fine-tuning','info',True)

    @torch.no_grad()
    def on_train_batch_end(self, outputs, batch, batch_idx):
        pre = self._in_pretrain()
        self.jepa_step += 1
        if self.latent_target=='sigreg':
            return   ##no EMA target
        ##the EMA target follows the encoder only while it is trained with the latent loss
        if not (pre or (self.jepa_weight>0 and self.finetune_freeze=='none')):
            return
        m = self.ema_decay
        if self.ema_decay_end is not None and self.pretrain_steps>0:
            fr = min(1.0, int(self.jepa_step)/self.pretrain_steps)
            m = self.ema_decay+(self.ema_decay_end-self.ema_decay)*fr
        for pt, po in zip(self.target_encoder.parameters(), self.encoder.parameters()):
            pt.mul_(m).add_(po.detach(), alpha=1.0-m)
