## 1.12.0
- New model `Saturn` (`dsipts/models/Saturn.py`): wrapper around the Saturn pretrained time-series ENCODER (Forgis,
  https://github.com/Forgis-Labs/Saturn, `saturn-1m/10m/20m` on the HF Hub). Code and weights are CC BY-NC-SA 4.0
  (non commercial), NOT vendored: optional dependency (`pip install git+https://github.com/Forgis-Labs/Saturn`),
  imported only when the model is built. Saturn has no forecasting head, so there is no zero-shot: a TiDE-like head is
  trained on the tokens of the target channels (past targets + past covariates + past categorical codes enter the
  encoder as channels), with the future covariates both as a whole-horizon summary (`fut_proj_dim`) and per step.
  Head: ONE MLP shared by all future steps on [target tokens, last values, whole-horizon future summary, covariates +
  embedding of step h], ~0.4M parameters at 144 -> 60 steps; output = anchor + window std x head.
  Options: `anchor` (`last` = last observed value, default, a zero head is persistence; `mean` = window mean, much
  worse at short lags), `freeze` (`backbone` = frozen encoder in eval mode, default, or `none` = fine-tune
  everything), `readout` (`middle` = block 4 of 8, default, or `final`), `use_past_covariates`, `use_categorical`,
  `last_steps` (last raw values of each target fed to the head, default 0 = off; no gain in our tests),
  `pretrained=False` (random weights, no download). Point losses, quantiles, crps; no gmm, no classification, no
  torch.compile. Recommended: `freeze: none`, lr 1e-4, GPU; the released models were trained on 512-step windows.
  On weather / ETTm2 (paper protocol, 1 seed) `freeze: none` + `anchor: last` gives test MASE 0.834 / 0.538, better
  than iTransformer (0.912 / 0.546); frozen encoder 0.931 / 0.600.
  Notes: the encoder is not scale invariant (it re-injects the channel level), results depend on the dsipts scaler;
  it attends jointly over (patch, channel) tokens, so memory grows fast with many past channels.
  hydra example `bash_examples/config_test/architecture/saturn.yaml`, tests `tests/test_saturn.py`.
  Install (Saturn is not a dsipts dependency, add it to the same environment):
      pip install git+https://github.com/Forgis-Labs/Saturn
      # uv: uv pip install --no-deps git+https://github.com/Forgis-Labs/Saturn  (its deps torch / huggingface_hub /
      #     safetensors are already there with dsipts)
  Without it `Saturn(...)` raises an ImportError with this command. Weights: downloaded from the HF Hub
  (`Forgis/saturn-10m`, ...) the first time the model is built, then read from the HF cache. Offline nodes: download
  once where there is internet, `python -c "from saturn import load_pretrained; load_pretrained('saturn-10m')"`,
  then `export HF_HUB_OFFLINE=1` in the jobs (or `model_path` = a local dir with config.json + model.safetensors).

## 1.11.0 
- GroupedTransformer: training-time options of s4casting's Nov 2026 transformer recipe (`configs/transformer.toml`),
  all off by default (same model, same checkpoint keys, same outputs): `cpm_p_max`, `cpm_min_patches`,
  `cpm_max_patches`, `cpm_min_context_steps` = Contiguous Patch Masking of the target past (TiRex), hidden blocks
  added to the loss (mean over future + hidden steps, as s4casting; gmm_nll, quantile, l1/mse);
  `covariate_dropout` + `covariate_horizon_dropout_p` (random subset of covariates dropped, kept ones cut over the
  forecast window); `context_min_steps` (random context length); `target_clamp` (targets clamped in the loss to the
  past mean +- norm_clamp*std). Active in training mode only. Head output cast to float32 (bf16 autocast).
  Tests: `tests/test_grouped_transformer.py`.

## 1.10.0
- Learning rate schedulers (`dsipts/models/schedulers.py`): `scheduler_config` keeps None = no scheduler (default) and a
  dict without `type` = StepLR per epoch (unchanged), and adds `type: cosine` stepped after every optimizer step:
  optional linear warmup (`warmup_steps`), cosine from lr to `min_lr_ratio`*lr (default 0.1) over `total_steps`
  (required: an int, or `auto` = max_epochs x steps per epoch), then constant. `warmup_steps=0, min_lr_ratio=0.1` = the
  s4casting schedule. Used by base_v2, base and D3VAE; a per-step scheduler with SAM is refused.
- `loss.csv` has an `lr` column (lr at each epoch's validation).
- `TimeSeries.load` works when `scheduler_config` (or `optim_config`) is None or missing (`dict(None)` crashed).
- hydra examples: `bash_examples/config_test/scheduler/` (`scheduler=none|step|cosine|cosine_warmup|cosine_auto`);
  `config_test/config.yaml` and `config_slurm.yaml` use `scheduler_config: null` instead of the constant StepLR
  (gamma 1.0, same behaviour); `train.py` adds the scheduler choice to the run version.

## 1.9.1
- Added lazy batching for large pandas dataset

## 1.8.1
- fixed chronos and timestral for comparison (device)

## 1.8.0
- fixed timeKAN
- added gnn loss
- added group transformer model https://github.com/alliander-opensource/s4casting/blob/main/src/s4casting/model/transformer.py

## 1.7.0
- Loss weights, used as given (not normalised) and multiplied together: `horizon_weights` model argument (one weight per future step) and `TimeSeries.load_signal(loss_weights='col')` (a dataset column weighting each target point, e.g. a model that has to be better on Sundays, or 0 to keep a bad target value in the inputs but out of the loss). They work with quantile, crps, l1 and mse losses, weight the validation loss that picks the best epoch too, are not used at inference, and raise an error with the losses and models that would ignore them; samples with NaN in the context are dropped as before, whatever their weight
## 1.6.0 
- Future covariates (numerical and categorical, possibly absent from the past and with any number of channels) are now supported by ITransformer, TimeKAN and TimesNet, and also feed TimeXER's exogenous attention branch; fixed the PatchTST/Samformer flags, multi-target crashes in Autoformer, Informer, DilatedConvED, Duet and NLinear, and the quantile/target mixing in the ITransformer and TimeXER outputs; TTM now rejects quantiles explcitly
## 1.5.0
- lot of bug fixing and differentiation between local and global forecaster
## 1.4.0
- bug fixing chronos2, group management and starting point management
## 1.3.0
- changed quantile management. Now you can use odd number of quantiles (0.5 must be in the list) care that the output columns changed the names!
## 1.2.1 
- added timestra
## 1.2.0
- fix CRPS usage
## 1.1.68
- added fix for loading a model saved in another machine (otherwise fail to load the correct pth)
## 1.1.65
- added new loss. Notice that some architecture have some bugs if the target is not a past covariate. TODO check if we can avoid to use the `target_index` value and for the model in which it is mandatory we need a flag to say it to the user
## 1.1.61 - 1.1.64
- custom loss anchor to mean and last value, bug fixing dlinear
## 1.1.57-1.1.58-1.1.59-1.1.60
- bug fix continual learning
## 1.1.56
- fixing continual learning no standard loss
## 1.1.55
- added missing files
## 1.1.54
- added https://github.com/luodhhh/ModernTCN and continual learining with reservoir (WIP see test config folder, config.yaml, compare.yaml, architecture/simple.yaml)
## 1.1.53
- running variance not batch variance
## 1.1.52
- reweighting of non-standard loss function
## 1.1.51
- Added default skip_compile=True for triton-torch version issue (under investigation)
## 1.1.50
- Early stopping implemented
## 1.1.49
- fredf loss implemented
## 1.1.48
- standardization of persistence loss factors
## 1.1.45-46
- fixed tune learning rate
## 1.1.44
- update loss function 
## 1.1.40
- removed aim for now, not working on python>12
## 1.1.39
- upgrade dependencies
## 1.1.38
- Added explicit warning to PYTORCH LIGHTNING
## 1.1.35 to 1.1.37
- fix lightening quarantine issue
## 1.1.34
- bug fixing lr finder
## 1.1.33
- added chronos v2
- update python

## 1.1.32
- timekan multioutput fix

## 1.1.31
- aim & logger back working
- fixed validation with few sampler

## 1.1.21-22-23-26-27-30 (2026-02-02)
- fixing lightening version support (not yet solved for version >2.6)
- removed aim (compatibility)
- logger

## 1.1.20 (2026-02-01)
- automation of tags, version etc using only the makefile
- update newer version of python
## 1.1.14 (2025-12-02)
- Add CHANGELOG to the pip page
- Bug fixing for non autoregressive models
- Added TimesNet, TimeKAN
- Added 0 shot and full shot TTM
- added more option parameter to define an experiment (`split_params`, `optim_config` and `train_config`)
## 1.1.13 (2025-12-02)

- Added weight for the WeightedRandomSampler (only for the training part)
- Bug fixing when using groups in the categorical variables
- TTM fixed for working with zeropad for shorter sequences and future covariates

## 1.1.12 (2025-11-07)
- Bug fixing dynamo stuff for `TTM`
- Bug fixing loading weights after training process ('dynamo module can not load weights`)
- Force to not compile some models (there are piece of code that are not aligned with dynamo)
- Bug fixing test configurations

## 1.1.11 (2025-11-06)
- Added `torch.compile` for better performance on recent GPU
- Stable `TTM` model according to version 1.1.5, still under debug, use at your own risk
- Bux Fixing `cprs` inference (now produces 3 quantiles: `[0.05, 0.5, 0.95]`). The `persistence_weight` is the value of `alpha` in the paper (between 0 and 1)

## 1.1.9 (2025-09-19)
- Added `cprs` https://arxiv.org/pdf/2412.15832v1 loss function. In this case use the quantile parameter to ask for the ensembles: `quantiles = [1,2,3,4,5,6,7,8,9,10]` will create 10 ensembles. For now the inference part will return just the mean, TODO: estimate a confidence interval with the ensembles 
- Added `long_lag` the L1 error will be modulated with a linear weight depending on the lag in the future: the penalization goes from `1` to `persistence_weight`

## 1.1.8 (2025-09-12)
- Added `Simple` model (just two linear layers)

## 1.1.7 (2025-09-08)
- bug fixing `DilatedConv`
## 1.1.5 (2025-08-29)
- rewriting most of the modules for handling different future and past categorical variables
- extension of categorical and future covariates in almost all the models
- `uv` full management of the package
- refactoring almost all the structure and documentation

## 1.1.4 (2025-08-22)
- added `restart: true` tro model configuration to restart the training procedure: carefurl the max_epochs should be increased if you need to retrain

## 1.1.4 (2025-07-29)
- bug fixing tuner learning rate
- added TTM model and TimeXer
- added compatibility with newer version of lightening and torch

## 1.1.1 
- added [SAM optimizer](https://arxiv.org/pdf/2402.10198) 
```bash
 python train.py  --config-dir=config_test --config-name=config architecture=itransformer dataset.path=/home/agobbi/Projects/ExpTS/data train_config.dirpath=tmp inference=tmp model_configs.optim=SAM +optim_config.rho=0.5
 ```