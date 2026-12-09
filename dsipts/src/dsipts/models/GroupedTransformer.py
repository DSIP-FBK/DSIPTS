## Copyright Contributors to the s4casting project, MPL-2.0
## https://github.com/alliander-opensource/s4casting/blob/main/src/s4casting/model/transformer.py
## Adapted to the DSIPTS batch structure; the layers are in grouped_transformer/layers.py

from typing import List, Union

import torch
from torch import nn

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
from .utils import Embedding_cat_variables
from .grouped_transformer.layers import SeriesPatchEncoder, PatchDecoder, TransformerLayer, masked_norm


class GroupedTransformer(Base):
    handle_multivariate = True
    handle_future_covariates = True
    handle_categorical_variables = True
    handle_quantile_loss = True
    description = get_scope(handle_multivariate,handle_future_covariates,handle_categorical_variables,handle_quantile_loss)
    description += '\n Grouped time-series transformer (s4casting): time attention + variable (group) attention on patches'

    def __init__(self,
                 latent_dim:int=64,
                 n_heads:int=4,
                 n_layers:int=2,
                 patch_size:int=8,
                 dropout_rate:float=0.0,
                 attn_bias:bool=True,
                 mlp_layers:int=2,
                 out_emb:Union[int,None]=None,
                 use_norm:bool=True,
                 norm_clamp:Union[float,None]=10.0,
                 norm_eps:float=1e-5,
                 group_gate_init:float=-3.0,
                 causal:bool=False,
                 future_num_in_past:Union[List[int],None]=None,
                 cpm_p_max:float=0.0,
                 cpm_min_patches:int=1,
                 cpm_max_patches:int=24,
                 cpm_min_context_steps:int=0,
                 covariate_dropout:bool=False,
                 covariate_horizon_dropout_p:float=0.0,
                 context_min_steps:Union[int,None]=None,
                 target_clamp:bool=False,
                 **kwargs)->None:
        """Grouped time-series transformer from s4casting (Alliander).

        Every variable (targets, past covariates, known-future covariates) is a series over the whole window
        past+future, with a mask that marks where it is observed (targets and past covariates: past only, future
        covariates: future, plus the past when they are also past variables). Each series is cut in patches
        (values + mask -> latent_dim), then each layer does time attention (RoPE) over the patches of a series and
        a gated group attention over the series of a patch. The target series are decoded back to time steps and
        the future part is returned.

        Args:
            latent_dim (int): embedding size. latent_dim // n_heads must be even (RoPE).
            n_heads (int): attention heads.
            n_layers (int): transformer layers.
            patch_size (int): patch length. past_steps is left-padded and future_steps right-padded to a multiple
                of it (padding is marked missing), so the past/future boundary falls on a patch boundary.
            dropout_rate (float): dropout in attention and MLP.
            attn_bias (bool): bias of the qkv/out projections.
            mlp_layers (int): layers of the feed-forward block (>=2).
            out_emb (int, optional): size of the decoded per-step embedding before the output head, default latent_dim.
            use_norm (bool): per-window instance norm of every series with masked statistics (RevIN-like, as in
                s4casting); the targets are de-normalized with the statistics of their past.
            norm_clamp (float, optional): clamp of the normalized inputs, None = off.
            norm_eps (float): added to the instance std.
            group_gate_init (float): initial logit of the group-attention gate (sigmoid(-3)~0.05: starts almost off).
            causal (bool): causal time attention (a patch sees only previous patches). Group attention is never causal.
            future_num_in_past (List[int], optional): for each future numerical variable, its index among the past
                variables (-1 if absent). A shared variable then becomes ONE series with past and future values;
                without it, it appears twice (filled by train.py).

        Training-time options of the s4casting recipe after its Nov 2026 upstream sync (configs/transformer.toml).
        They act only in training mode (never in validation or inference) and add no parameter, so with their
        defaults (all off) the model is exactly the previous one, checkpoints included:

            cpm_p_max (float): Contiguous Patch Masking (TiRex, Auer et al. 2025; s4casting task 'cpm', p_max 0.25).
                Per sample a block length U{cpm_min_patches..cpm_max_patches} patches and a probability
                p ~ U(0, cpm_p_max) are drawn; the past of the targets is cut in blocks anchored at the end of the
                past, and each block is hidden from the input with probability p. The hidden values become extra
                loss targets (the decoder output over the past), so the loss is the mean over the future steps and
                the hidden past steps together, as in s4casting. 0 = off. Works with loss_type gmm_nll, the
                quantile loss and l1/mse.
            cpm_min_patches, cpm_max_patches (int): block length bounds in patches (s4casting: 1 and 2 days).
            cpm_min_context_steps (int): leading steps of the visible past that are never hidden by CPM
                (s4casting min_context_days, 2 days).
            covariate_dropout (bool): per sample, a random number (0..all) of the covariate series is dropped
                over the whole window (s4casting covariate_dropout).
            covariate_horizon_dropout_p (float): each kept covariate is hidden over the forecast window with this
                probability: half of the draws from its start (a past-only covariate), half from a random step
                onward (a forecast that runs out). Needs covariate_dropout (s4casting: 0.3).
            context_min_steps (int, optional): random context length per sample, U[context_min_steps, past
                length]; the older steps are masked for every series (s4casting draws the context in days).
            target_clamp (bool): clamp the targets in the loss to mean +- norm_clamp*std of their observed past, as
                s4casting does in normalized space (bounds the loss of outliers). Needs use_norm and norm_clamp.

        bf16 mixed precision: TimeSeries.train_model(precision='bf16'); the head output is cast to float32.

        Any DSIPTS loss works (l1/mse, quantiles, crps, persistence losses, classification) and also
        loss_type='gmm_nll' (s4casting's GMMHead + NLL, n_gaussians components, now in Base): the de-normalization
        goes through Base.rescale_output, which treats the mixture parameters correctly.
        """
        super().__init__(**kwargs)
        self.save_hyperparameters(logger=False)

        self.patch_size = patch_size
        self.use_norm = use_norm
        self.norm_clamp = norm_clamp
        self.norm_eps = norm_eps
        self.future_num_in_past = list(future_num_in_past) if future_num_in_past is not None else None
        assert 0.0<=cpm_p_max<=1.0, f'cpm_p_max must be in [0, 1], got {cpm_p_max}'
        assert 1<=cpm_min_patches<=cpm_max_patches, f'need 1 <= cpm_min_patches <= cpm_max_patches, got {cpm_min_patches}, {cpm_max_patches}'
        assert 0.0<=covariate_horizon_dropout_p<=1.0, f'covariate_horizon_dropout_p must be in [0, 1], got {covariate_horizon_dropout_p}'
        assert covariate_horizon_dropout_p==0 or covariate_dropout, 'covariate_horizon_dropout_p needs covariate_dropout=True'
        assert context_min_steps is None or 1<=context_min_steps<=self.past_steps, f'context_min_steps must be in [1, past_steps], got {context_min_steps}'
        assert not target_clamp or (use_norm and norm_clamp is not None), 'target_clamp needs use_norm=True and a norm_clamp'
        if cpm_p_max>0:
            assert self.n_classes==0 and self.loss_type in ('gmm_nll','l1','mse') and (self.loss_type!='mse' or len(self.quantiles)==0), \
                f'cpm_p_max>0 works with loss_type gmm_nll, the quantile loss (l1 + quantiles) or l1/mse, not {self.loss_type}'
            assert self.persistence_weight==0 or self.use_gmm or self.use_quantiles, 'cpm_p_max>0 does not support the persistence penalty losses'
            assert getattr(self, 'horizon_weights', None) is None, 'cpm_p_max>0 does not support horizon_weights'
        self.cpm_p_max = cpm_p_max
        self.cpm_min_patches = cpm_min_patches
        self.cpm_max_patches = cpm_max_patches
        self.cpm_min_context_steps = cpm_min_context_steps
        self.covariate_dropout = covariate_dropout
        self.covariate_horizon_dropout_p = covariate_horizon_dropout_p
        self.context_min_steps = context_min_steps
        self.target_clamp = target_clamp
        self._aux = None   ## per-forward tensors the loss needs (CPM targets, target statistics)
        if self.future_channels>0 and self.future_num_in_past is None:
            beauty_string('GroupedTransformer: future_num_in_past not given, future variables also present in the past will appear twice','info',self.verbose)

        P = patch_size
        self.Lp = -(-self.past_steps//P)*P     ## padded past
        self.Hp = -(-self.future_steps//P)*P   ## padded future
        self.W = self.Lp+self.Hp
        self.n_patches = self.W//P
        if out_emb is None:
            out_emb = latent_dim

        ## categorical variables: one embedding per time step, averaged per patch and added to every series token
        ## (it replaces the unix-time/lat-lon embedding of s4casting). Zero-initialized projection as there.
        self.use_cat_past = len(self.embs_past)>0
        self.use_cat_fut = len(self.embs_fut)>0
        if self.use_cat_past:
            self.emb_past = Embedding_cat_variables(self.past_steps,self.emb_dim,self.embs_past, reduction_mode=self.reduction_mode,use_classical_positional_encoder=self.use_classical_positional_encoder,device = self.device)
            self.proj_cat_past = nn.Linear(self.emb_past.output_channels, latent_dim)
            nn.init.zeros_(self.proj_cat_past.weight)
        if self.use_cat_fut:
            self.emb_fut = Embedding_cat_variables(self.future_steps,self.emb_dim,self.embs_fut, reduction_mode=self.reduction_mode,use_classical_positional_encoder=self.use_classical_positional_encoder,device = self.device)
            self.proj_cat_fut = nn.Linear(self.emb_fut.output_channels, latent_dim)
            nn.init.zeros_(self.proj_cat_fut.weight)

        self.patch_encoder = SeriesPatchEncoder(latent_dim, P)
        self.layers = nn.ModuleList([TransformerLayer(latent_dim, n_heads, self.n_patches, dropout=dropout_rate,
                                                      attn_bias=attn_bias, mlp_layers=mlp_layers, norm_eps=norm_eps,
                                                      group_gate_init=group_gate_init, causal=causal)
                                     for _ in range(n_layers)])
        self.patch_decoder = PatchDecoder(latent_dim, out_emb, P)
        self.head = nn.Linear(out_emb, self.mul)

    def can_be_compiled(self):
        ## index lists are read from the batch (idx_target) with .tolist()
        return False

    def _series(self, batch):
        """Build the (B, W, F) values and mask of all the series, targets first."""
        x = batch['x_num_past'].float()
        B, L, Cp = x.shape
        H = self.future_steps
        dev = x.device
        s = self.Lp-L   ## start of the past inside the window

        idx_target = batch.get('idx_target', None)
        if idx_target is not None and idx_target.numel()>0:
            tgt_idx = [int(i) for i in idx_target[0].tolist()]
        else:
            tgt_idx = []   ## targets not among the past variables: fully missing target series
        nt = self.out_channels

        skip_fut = []
        if batch.get('idx_target_future', None) is not None:
            skip_fut = [int(i) for i in batch['idx_target_future'][0].tolist()]
        x_fut = batch['x_num_future'].float() if 'x_num_future' in batch.keys() else None

        ## future variables: mapped onto a past one (shared series) or future-only
        mapped = {}       ## past idx -> future idx
        fut_only = []
        if x_fut is not None:
            for f in range(x_fut.shape[2]):
                if f in skip_fut:
                    continue
                j = self.future_num_in_past[f] if (self.future_num_in_past is not None and f<len(self.future_num_in_past)) else -1
                if j is not None and 0<=j<Cp and j not in tgt_idx:
                    mapped[j] = f
                else:
                    fut_only.append(f)
        past_only = [j for j in range(Cp) if j not in tgt_idx and j not in mapped]
        shared = list(mapped.keys())

        F = nt+len(past_only)+len(shared)+len(fut_only)
        v = torch.zeros((B, self.W, F), device=dev)
        m = torch.zeros((B, self.W, F), device=dev)
        k = 0
        if len(tgt_idx)>0:
            v[:, s:self.Lp, :nt] = x[:, :, tgt_idx]
            m[:, s:self.Lp, :nt] = 1
        k = nt
        cols = past_only+shared
        if len(cols)>0:
            v[:, s:self.Lp, k:k+len(cols)] = x[:, :, cols]
            m[:, s:self.Lp, k:k+len(cols)] = 1
        k += len(past_only)
        fcols = [mapped[j] for j in shared]+fut_only
        if len(fcols)>0:
            Hf = x_fut.shape[1]
            v[:, self.Lp:self.Lp+Hf, k:k+len(fcols)] = x_fut[:, :, fcols]
            m[:, self.Lp:self.Lp+Hf, k:k+len(fcols)] = 1

        ok = torch.isfinite(v)
        m = m*ok
        v = torch.where(ok, v, torch.zeros_like(v))
        return v, m, nt

    def _cat_embedding(self, batch, B, dev):
        """(B, n_patches, latent_dim) or None"""
        out = None
        if self.use_cat_past and 'x_cat_past' in batch.keys():
            e = self.proj_cat_past(self.emb_past(B, batch['x_cat_past'].to(dev)))
            out = torch.zeros((B, self.W, e.shape[-1]), device=dev, dtype=e.dtype)
            out[:, self.Lp-e.shape[1]:self.Lp] = e
        if self.use_cat_fut and 'x_cat_future' in batch.keys():
            e = self.proj_cat_fut(self.emb_fut(B, batch['x_cat_future'].to(dev)))
            if out is None:
                out = torch.zeros((B, self.W, e.shape[-1]), device=dev, dtype=e.dtype)
            out[:, self.Lp:self.Lp+e.shape[1]] = e
        if out is None:
            return None
        return out.reshape(B, self.n_patches, self.patch_size, -1).mean(2)

    def _train_masks(self, m:torch.Tensor, nt:int, L:int):
        """Training-only masking of the series mask m (B, W, F) in place: random context length, covariate
        dropout (+ horizon cut), CPM of the target past. Returns the (B, W) boolean CPM mask (or None).

        :meta private:
        """
        B, W, F = m.shape
        dev = m.device
        H = self.future_steps
        s = self.Lp-L                                    ## first real past step inside the window
        pos = torch.arange(W, device=dev).view(1, W)
        start = torch.full((B, 1), s, device=dev)        ## first visible past step per sample
        if self.context_min_steps is not None and self.context_min_steps<L:
            ctx = torch.randint(self.context_min_steps, L+1, (B, 1), device=dev)
            start = self.Lp-ctx
            m.mul_((pos>=start).logical_or(pos>=self.Lp).unsqueeze(-1).to(m.dtype))

        Fc = F-nt
        if self.covariate_dropout and Fc>0:
            rank = torch.rand(B, Fc, device=dev).argsort(dim=1).argsort(dim=1)    ## random order of the covariates
            keep = rank<torch.randint(0, Fc+1, (B, 1), device=dev)                ## a random subset of 0..Fc of them
            m[:, :, nt:].mul_(keep.unsqueeze(1).to(m.dtype))
            if self.covariate_horizon_dropout_p>0:
                hit = keep & (torch.rand(B, Fc, device=dev)<self.covariate_horizon_dropout_p)
                cut = torch.randint(1, H, (B, Fc), device=dev) if H>1 else torch.zeros((B, Fc), dtype=torch.long, device=dev)
                cut = torch.where(torch.rand(B, Fc, device=dev)<0.5, torch.zeros_like(cut), cut)
                hide = hit.unsqueeze(1) & (pos.unsqueeze(-1)>=self.Lp+cut.unsqueeze(1))   ## B, W, Fc
                m[:, :, nt:].mul_((~hide).to(m.dtype))

        if self.cpm_p_max<=0 or nt==0:
            return None
        P = self.patch_size
        block = torch.randint(self.cpm_min_patches, self.cpm_max_patches+1, (B, 1), device=dev)*P
        p = torch.rand(B, 1, device=dev)*self.cpm_p_max
        maskable = (self.Lp-start-self.cpm_min_context_steps).clamp(min=0)
        n_blocks = maskable//block                        ## whole blocks, anchored at the end of the past
        j = (self.Lp-1-pos)//block                        ## block index of each past step, counted from the end
        in_blocks = (pos<self.Lp) & (j<n_blocks)
        draw = torch.rand(B, self.n_patches+1, device=dev)<p        ## one draw per block (at most n_patches blocks)
        cpm = in_blocks & torch.gather(draw, 1, j.clamp(0, self.n_patches).expand(B, W))
        visible = m[:, :, :nt].amax(dim=2).bool() & (pos<self.Lp)
        ## never hide the whole visible past of a sample (s4casting redraws; here that sample is left unmasked)
        cpm = cpm & visible
        cpm = cpm & (visible & ~cpm).any(dim=1, keepdim=True)
        m[:, :, :nt].mul_((~cpm).unsqueeze(-1).to(m.dtype))
        return cpm

    def forward(self, batch:dict)->torch.Tensor:
        v, m, nt = self._series(batch)
        B, W, F = v.shape
        H = self.future_steps
        L = batch['x_num_past'].shape[1]
        self._aux = None
        cpm = None
        v_true = None
        if self.training:
            if self.cpm_p_max>0:
                v_true = v[:, :, :nt].clone()
                m_true = m[:, :, :nt].clone()
            cpm = self._train_masks(m, nt, L)

        if self.use_norm:
            v, mean, std = masked_norm(v, m, eps=self.norm_eps, clamp=self.norm_clamp)
        else:
            v = v*m

        tok = self.patch_encoder(v, m)                       ## B, F, N, D
        cat = self._cat_embedding(batch, B, v.device)
        if cat is not None:
            tok = tok+cat[:, None]

        ## a series is a key of the group attention in a patch only if it is observed there; targets always
        ## (otherwise a patch with no observed series has no key -> NaN)
        key_present = m.reshape(B, self.n_patches, self.patch_size, F).bool().any(dim=2)
        key_present[..., :nt] = True
        key_present = key_present.flatten(0, 1)

        for layer in self.layers:
            tok = layer(tok, key_present)

        z = tok[:, :nt].reshape(B*nt, self.n_patches, -1)
        z_all = self.head(self.patch_decoder(z)).float()     ## B*nt, W, mul (float32 also under bf16 autocast)
        z = z_all[:, self.Lp:self.Lp+H].reshape(B, nt, H, self.mul).permute(0, 2, 1, 3)   ## B, H, nt, mul

        rescale = self.use_norm and not self.is_classification
        if rescale:
            loc, scale = mean[:, :, :nt].unsqueeze(-1), std[:, :, :nt].unsqueeze(-1)
            z = self.rescale_output(z, loc=loc, scale=scale)

        aux = {}
        if self.target_clamp:
            aux['lo'] = (mean[:, :, :nt]-self.norm_clamp*std[:, :, :nt]).detach()   ## B, 1, nt
            aux['hi'] = (mean[:, :, :nt]+self.norm_clamp*std[:, :, :nt]).detach()
        if cpm is not None and bool(cpm.any()):
            s = self.Lp-L
            zp = z_all[:, s:self.Lp].reshape(B, nt, L, self.mul).permute(0, 2, 1, 3)   ## B, L, nt, mul
            if rescale:
                zp = self.rescale_output(zp, loc=loc, scale=scale)
            hidden = cpm[:, s:self.Lp].unsqueeze(-1) & m_true[:, s:self.Lp].bool()     ## B, L, nt
            aux['cpm_pred'] = zp
            aux['cpm_y'] = torch.where(hidden, v_true[:, s:self.Lp], torch.full_like(v_true[:, s:self.Lp], float('nan')))
        self._aux = aux if aux else None
        return z

    def _pointwise_loss(self, y_hat:torch.Tensor, y:torch.Tensor)->torch.Tensor:
        """Mean loss over the finite entries of y (B, T, C), in the units of one element of Base's loss.

        :meta private:
        """
        ok = torch.isfinite(y)
        if self.use_gmm:
            return self.loss(y_hat, y)                    ## GaussianMixtureNLL already skips non-finite targets
        yy = torch.where(ok, y, torch.zeros_like(y))
        if self.use_quantiles:
            q = torch.tensor(self.quantiles, device=y_hat.device, dtype=y_hat.dtype).view(1, 1, 1, -1)
            e = yy.unsqueeze(-1)-y_hat
            el = torch.maximum((q-1)*e, q*e).mean(-1)     ## B, T, C (mean over the levels, as QuantileLossMO)
        else:
            e = yy-y_hat[..., 0]
            el = e.abs() if self.loss_type=='l1' else e**2
        return el[ok].mean()

    def compute_loss(self, batch, y_hat):
        """Base loss on the future, with the targets clamped (target_clamp) and the CPM-hidden past steps added
        (cpm_p_max): loss = (N_future*L_future + N_cpm*K*l_cpm)/(N_future+N_cpm), where l_cpm is the mean loss of
        one hidden element and K turns it into Base's units (the quantile loss sums over the horizon: K =
        future_steps; otherwise 1). It is the mean over all loss elements, as s4casting's masked loss.

        :meta private:
        """
        aux, self._aux = self._aux, None
        if aux is None:
            return super().compute_loss(batch, y_hat)
        if 'lo' in aux:
            batch = dict(batch)
            y = batch['y'].to(y_hat.device)
            batch['y'] = torch.minimum(torch.maximum(y, aux['lo']), aux['hi'])
        loss = super().compute_loss(batch, y_hat)
        if 'cpm_y' in aux:
            yc = aux['cpm_y']
            if 'lo' in aux:
                yc = torch.minimum(torch.maximum(yc, aux['lo']), aux['hi'])   ## NaN stays NaN
            n_cpm = int(torch.isfinite(yc).sum())
            if n_cpm>0:
                n_fut = batch['y'].numel()
                K = self.future_steps if (self.use_quantiles and not self.use_gmm) else 1
                l_cpm = self._pointwise_loss(aux['cpm_pred'], yc)
                loss = (n_fut*loss+n_cpm*K*l_cpm)/(n_fut+n_cpm)
        return loss
