## Wrapper around Saturn (Forgis, https://github.com/Forgis-Labs/Saturn), a pretrained time-series ENCODER
## (no forecasting head is released). The code and the weights are CC BY-NC-SA 4.0 (non commercial, share
## alike), NOT compatible with the MIT license of dsipts: the network is NOT vendored here, it is an optional
## dependency installed by the user:
##     pip install git+https://github.com/Forgis-Labs/Saturn
## and imported only when this model is built. The weights (Forgis/saturn-{1m,10m,20m}) are downloaded from
## the HF Hub the first time and then read from the HF cache (HF_HUB_OFFLINE=1 on offline nodes).

from typing import Union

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
from .utils import get_scope, Embedding_cat_variables

SATURN_INSTALL = 'pip install git+https://github.com/Forgis-Labs/Saturn'
SATURN_PATCH = 16       ## time steps per token (saturn.config.PATCH_SIZE)
SATURN_CONTEXT = 512    ## training window of the released models
SATURN_MIDDLE = 3       ## index of block 4 of 8 in hidden_states (saturn.encoder.MIDDLE_BLOCK)


class Saturn(Base):
    handle_multivariate = True
    handle_future_covariates = True
    handle_categorical_variables = True
    handle_quantile_loss = True
    handle_gmm = False   ## the head output is rescaled by the window sigma, not valid for gmm parameters
    description = get_scope(handle_multivariate,handle_future_covariates,handle_categorical_variables,handle_quantile_loss)
    description += '\n PRETRAINED ENCODER (CC BY-NC-SA 4.0, optional dependency: '+SATURN_INSTALL+') + TiDE-like forecasting head trained here'

    def __init__(self,
                 model_path:str = 'saturn-10m',
                 pretrained:bool = True,
                 freeze:str = 'backbone',
                 readout:str = 'middle',
                 use_past_covariates:bool = True,
                 use_categorical:bool = True,
                 context_dim:int = 32,
                 fut_proj_dim:int = 4,
                 last_steps:int = 0,
                 head:str = 'mlp',
                 hidden_size:int = 128,
                 dropout_rate:float = 0.1,
                 **kwargs)->None:
        """Saturn encoder (frozen or fine-tuned) + forecasting head, as a dsipts model.

        Encoder (pretrained): every past variable is a channel of the window (B, past_steps, C): the targets
        x_num_past[:, :, idx_target], the other past numerical variables (use_past_covariates) and the past
        categorical variables as raw codes (use_categorical). Saturn standardises each channel over the window
        and attends jointly over time patches and channels; it does not know which channel is which, the head
        reads the tokens of the TARGET channels only: z_c = tokens[:, :, c] flattened, (N*d,) per target,
        N = ceil(past_steps/16).

        Head (trained here, TiDE-like), in the standardised space of each target:
            f_h    = [x_num_future[h], emb(x_cat_future[h], step h)]   (future covariates of step h)
            g      = flatten_h(Linear_proj(f_h))                       (WHOLE horizon, fut_proj_dim per step)
            r_c    = (x_c[-last_steps:] - mu_c) / sigma_c              (last raw values of target c, standardised)
            out_h  = MLP([z_c, r_c, g, f_h]) (+ target_emb_c)          (ONE MLP shared by all future steps, mul values)
            y_hat  = mu_c + sigma_c * out_h                            (window mean / std of target c)
        Every step sees the covariates of the whole horizon through g (e.g. a long cold spell) and those of its
        own step through the MLP; future covariates are known at forecast time, so there is no leakage. The raw
        last values r_c give the head the last observation and the recent dynamics, which the patch tokens (16 steps,
        standardised over the whole window) blur: they matter at short lags.
        The MLP is the same for every step h, which it tells apart through f_h (the step embedding is in it): no
        per-step weights, so the head stays small (about (N*d)*hidden_size, ~0.4M for 144 steps with saturn-10m) and
        close steps get close forecasts. Its first layer is split: W [z_c, r_c, g] is computed once per window and
        W' f_h once per step, then summed (= the same Linear on the concatenation).
        head='dense' is the first version (per-step projection Linear([z_c, r_c, g]) -> H*context_dim + linear skip
        to H*mul, then MLP([ctx_h, f_h])): 5.5M parameters at H=60, it overfits after one epoch and gives jagged
        trajectories. Kept only to reload the models trained with it.
        Future columns that are targets (idx_target_future) are zeroed (they would leak y). A variable that is
        both past and future enters the encoder (past values) and the head (future values).

        Output: (BS, future_steps, out_channels, mul). Point losses, quantiles and crps; no gmm, no classification.

        Args:
            model_path (str): 'saturn-1m' / 'saturn-10m' / 'saturn-20m', a HF repo id or a local directory
                with config.json + model.safetensors.
            pretrained (bool): False = same architecture with random weights, no download (tests, ablations);
                model_path must then be one of the keywords.
            freeze (str): 'backbone' = frozen encoder in eval mode (no dropout), only the head is trained
                (the use Saturn is released for); 'none' = fine-tune everything (keep lr small).
            readout (str): 'middle' = output of block 4 of 8 (the readout Saturn picks on CAFE), 'final' = final
                tokens after the last LayerNorm.
            use_past_covariates (bool): False = only the target channels enter the encoder.
            use_categorical (bool): past categorical variables enter the encoder as raw-code channels. The future
                categorical variables always enter the head through embeddings (embs_fut).
            context_dim (int): size of the per-step context vector (head='dense' only).
            fut_proj_dim (int): size of each step's projection in the whole-horizon summary g (TiDE's r).
            head (str): 'mlp' = one MLP shared by the future steps (default); 'dense' = first version, only to
                reload the models trained with it.
            last_steps (int): last raw (window-standardised) values of each target fed to the head, 0 = none
                (default, keeps the models trained before the option loadable); 16 = one patch is a good start.
            hidden_size (int): hidden size of the per-step MLP.
            dropout_rate (float): dropout in the head.
        """
        super().__init__(**kwargs)
        self.save_hyperparameters(logger=False)

        assert self.n_classes==0, 'Saturn: classification is not supported'
        assert freeze in ['none','backbone'], f"Saturn: freeze must be 'none' or 'backbone' (the head is always trained), got {freeze}"
        assert readout in ['middle','final'], f"Saturn: readout must be 'middle' or 'final', got {readout}"
        try:
            from saturn import load_pretrained, SaturnEncoder, get_config
        except ImportError as e:
            raise ImportError(f'Saturn is an optional dependency (license CC BY-NC-SA 4.0, non commercial): {SATURN_INSTALL}') from e

        if pretrained:
            self.encoder = load_pretrained(model_path)
        else:
            self.encoder = SaturnEncoder(get_config(model_path))
        self.freeze = freeze
        self.readout = readout
        self.use_past_covariates = use_past_covariates
        self.use_categorical = use_categorical
        d = self.encoder.d_model
        H = self.future_steps
        N = -(-self.past_steps//SATURN_PATCH)
        if self.past_steps%SATURN_PATCH:
            beauty_string(f'Saturn: past_steps={self.past_steps} is not a multiple of {SATURN_PATCH}, the encoder right-pads the window','info',True)
        if self.past_steps!=SATURN_CONTEXT:
            beauty_string(f'Saturn: the released models were trained on windows of {SATURN_CONTEXT} steps, past_steps={self.past_steps}','info',self.verbose)

        ## head
        self.context_dim = context_dim
        assert 0<=last_steps<=self.past_steps, f'Saturn: last_steps must be in [0, past_steps], got {last_steps}'
        self.last_steps = last_steps
        assert head in ['mlp','dense'], f"Saturn: head must be 'mlp' or 'dense', got {head}"
        self.head = head
        n_in = N*d + last_steps
        ## future categorical variables + the step index (learned positional embedding, also when there is none)
        self.emb_fut = Embedding_cat_variables(H, self.emb_dim, self.embs_fut, reduction_mode=self.reduction_mode,
                                               use_classical_positional_encoder=self.use_classical_positional_encoder, device=self.device)
        n_fut = self.future_channels + self.emb_fut.output_channels
        self.fut_proj = nn.Linear(n_fut, fut_proj_dim)
        if head=='mlp':
            ## first layer of the shared MLP, split into the per-window part and the per-step part
            self.in_window = nn.Linear(n_in + H*fut_proj_dim, hidden_size)
            self.in_step = nn.Linear(n_fut, hidden_size, bias=False)
            self.target_emb = nn.Parameter(torch.zeros(self.out_channels, hidden_size))
            self.mlp = nn.Sequential(nn.GELU(), nn.Dropout(dropout_rate),
                                     nn.Linear(hidden_size, hidden_size), nn.GELU(), nn.Dropout(dropout_rate),
                                     nn.Linear(hidden_size, self.mul))
        else:
            self.skip = nn.Linear(n_in, H*self.mul)
            self.target_emb = nn.Parameter(torch.zeros(self.out_channels, context_dim))
            self.to_context = nn.Linear(n_in + H*fut_proj_dim, H*context_dim)
            self.mlp = nn.Sequential(nn.Linear(context_dim+n_fut, hidden_size), nn.GELU(), nn.Dropout(dropout_rate),
                                     nn.Linear(hidden_size, hidden_size), nn.GELU(), nn.Dropout(dropout_rate),
                                     nn.Linear(hidden_size, self.mul))

        if freeze=='backbone':
            for p in self.encoder.parameters():
                p.requires_grad = False
        n_enc = sum(p.numel() for p in self.encoder.parameters())
        n_train = sum(p.numel() for p in self.parameters() if p.requires_grad)
        n_head = sum(p.numel() for n, p in self.named_parameters() if not n.startswith('encoder.'))
        beauty_string(f'Saturn {model_path} (pretrained={pretrained}, freeze={freeze}, readout={readout}): encoder {n_enc} parameters, head {n_head}, {n_train} trainable, {N} patches','info',self.verbose)

    def can_be_compiled(self):
        return False

    def train(self, mode:bool=True):
        ## a frozen encoder stays in eval mode (no dropout inside the blocks) whatever lightning does
        super().train(mode)
        if self.freeze=='backbone':
            self.encoder.eval()
        return self

    def forward(self, batch:dict)->torch.Tensor:
        ##inference_on_set passes CPU batches (Lightning moves them only in fit): move to the model device here
        batch = {k:(v.to(self.device) if torch.is_tensor(v) else v) for k,v in batch.items()}
        x = batch['x_num_past'].float()
        B, L, Cp = x.shape
        H = self.future_steps

        idx_target = batch.get('idx_target', None)
        assert idx_target is not None and idx_target.numel()>0, 'Saturn: the targets must be among the past variables'
        tgt_idx = [int(i) for i in idx_target[0].tolist()]
        n_tgt = len(tgt_idx)

        ## encoder window: targets first, then the covariates
        chans = [x[:, :, tgt_idx]]
        if self.use_past_covariates:
            others = [j for j in range(Cp) if j not in tgt_idx]
            if len(others)>0:
                chans.append(x[:, :, others])
            if self.use_categorical and 'x_cat_past' in batch.keys() and batch['x_cat_past'].shape[2]>0:
                chans.append(batch['x_cat_past'].float())
        window = torch.cat(chans, dim=2)

        out = self.encoder(window, return_hidden_states=(self.readout=='middle'))
        tok = out.hidden_states[SATURN_MIDDLE] if self.readout=='middle' else out.tokens   # (B, N, C, d)
        z = tok[:, :, :n_tgt].permute(0, 2, 1, 3).reshape(B, n_tgt, -1).float()            # (B, n_tgt, N*d)

        ## window statistics of the targets (the ones Saturn normalises with): head space and output scale
        xt = x[:, :, tgt_idx]
        mu = xt.mean(dim=1)
        sigma = (((xt-mu[:, None])**2).mean(dim=1)+1e-5).sqrt()
        if self.last_steps>0:
            r = ((xt[:, L-self.last_steps:]-mu[:, None])/sigma[:, None]).permute(0, 2, 1)    # (B, n_tgt, last_steps)
            z = torch.cat([z, r], dim=-1)

        fut = [self.emb_fut(B, batch['x_cat_future'] if 'x_cat_future' in batch.keys() else None)]
        if self.future_channels>0:
            xf = batch['x_num_future'].float()
            if batch.get('idx_target_future', None) is not None and batch['idx_target_future'].numel()>0:
                xf = xf.clone()
                xf[:, :, [int(i) for i in batch['idx_target_future'][0].tolist()]] = 0.0
            fut.insert(0, xf)
        fut = torch.cat(fut, dim=2)                                                         # (B, H, n_fut)
        g = self.fut_proj(fut).reshape(B, 1, -1).expand(B, n_tgt, -1)                       # whole horizon
        zg = torch.cat([z, g], dim=-1)
        if self.head=='mlp':
            hid = self.in_window(zg)[:, :, None] + self.in_step(fut)[:, None] + self.target_emb[:n_tgt, None, :]
            res = self.mlp(hid)                                                             # (B, n_tgt, H, mul)
        else:
            skip = self.skip(z).reshape(B, n_tgt, H, self.mul)
            ctx = self.to_context(zg).reshape(B, n_tgt, H, self.context_dim) + self.target_emb[:n_tgt, None, :]
            fut = fut[:, None].expand(B, n_tgt, H, fut.shape[-1])
            res = skip + self.mlp(torch.cat([ctx, fut], dim=-1))                            # (B, n_tgt, H, mul)

        ## back to the input scale
        res = mu[:, :, None, None] + sigma[:, :, None, None]*res
        return res.permute(0, 2, 1, 3)                                                      # (B, H, n_tgt, mul)
