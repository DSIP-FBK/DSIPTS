
from dsipts import beauty_string
from omegaconf import DictConfig, OmegaConf
from hydra.core.hydra_config import HydraConfig
import hydra
import os
import shutil
import traceback
from utils import select_model, check_split_parameters
import time

VERBOSE = True


@hydra.main(version_base=None)
def train(conf: DictConfig) -> None:
    """Train a DL model

    Args:
        conf (DictConfig): dictionary whit all the parameters (split, normalization and training). Some of the parameters required will be filled looking to the timeserie definition. See the examples in the repo.
    """

    K = 'architecture'
    tasks = HydraConfig.get()['overrides']['task']
    version_modifier = ''
    for t in tasks:
        if 'model_configs' in t:
            version_modifier+=t.split('model_configs.')[1] ##cerco solo quelli che modifico
        elif 'train_config' in t:
            version_modifier+=t.split('train_config.')[1] ##cerco solo quelli che modifico
        elif 'optim_config' in t:
            version_modifier+=t.split('optim_config.')[1] ##cerco solo quelli che modifico
        elif 'split_params' in t:
            version_modifier+=t.split('split_params.')[1] ##cerco solo quelli che modifico
        elif 'scheduler_config' in t:
            version_modifier+=t.split('scheduler_config.')[1] ##e.g. total_steps=2000
        elif t.startswith('scheduler='):
            version_modifier+=t.replace('=','_') ##scheduler group (config_test/scheduler), e.g. scheduler_cosine
    version = str(conf.ts.version)
    if version_modifier!='':
        version = version+'_'+version_modifier
    conf.ts.version = version
    selection = HydraConfig.get()['runtime']['choices'][K]+'_'+conf.ts.name+'_'+version
    beauty_string(selection,'block', VERBOSE)

    ##OCCHIO CHE tutti questi dataset hanno y come target! ###############################################
    if conf.dataset.dataset == 'dst': 
        from load_data.load_data_dst import load_data
    elif conf.dataset.dataset == 'incube': 
        from load_data.load_data_incube import load_data
    elif conf.dataset.dataset == 'pollen': 
        from load_data.load_data_pollen import load_data
    elif conf.dataset.dataset == 'synthetic': 
        from load_data.load_data_generated import load_data
    else:
        from load_data.load_data_public import load_data
    try:
        ts = load_data(conf)
    except Exception:
        beauty_string(f"LOADING {conf.dataset.dataset} ERROR {traceback.format_exc()}",'', True)
        raise 

    ts.set_verbose(VERBOSE)
    ######################################################################################################
    check_split_parameters(conf)
    ######################################################################################################
    model_conf = conf.model_configs
    if model_conf is None:
        model_conf = {}

    model_conf['past_channels'] = len(ts.past_variables)
    model_conf['future_channels'] = len(ts.future_variables)
    model_conf['embs_past'] = [ts.dataset[c].nunique() for c in ts.cat_past_var]
    model_conf['embs_fut'] = [ts.dataset[c].nunique() for c in ts.cat_fut_var]
    model_conf['out_channels'] = len(ts.target_variables)
    
    if 'ttm' in conf.model.type:
    # if conf.model.type in ['ttm','chronos2']:
        # preprocessing and validation bridge specifically designed for "Channel-Independent" or multi-variate Time Series models
        
        past_set = set(ts.past_variables)
        if not set(ts.future_variables).issubset(past_set):
            raise ValueError(beauty_string("Some future continuous variables do not exist in the past", '', True))
        
        cat_past_set = set(ts.cat_past_var)
        if not set(ts.cat_fut_var).issubset(cat_past_set):
            raise ValueError(beauty_string("Some future categorical variables do not exist in the past", '', True))

        # We enumerate the list to get (index, name) pairs, then filter
        # indices_target_channels
        model_conf['prediction_channel_indices'] = [i for i, var in enumerate(ts.past_variables) if var in ts.target_variables]
        # indices_exogenous_channels
        model_conf['exogenous_channel_indices_cont'] = [i for i, var in enumerate(ts.past_variables) if var in ts.future_variables]
        # indices_exogenous_channels
        model_conf['exogenous_channel_indices_cat'] = [i for i, var in enumerate(ts.cat_past_var) if var in ts.cat_fut_var]

        # import numpy as np
        # assert set(ts.future_variables).intersection(set(ts.past_variables)) == set(ts.future_variables),  beauty_string("TTM  does not allow future features that are not in the past",'', True)
        # assert set(ts.cat_fut_var).intersection(set(ts.cat_past_var)) == set(ts.cat_fut_var),  beauty_string("TTM  does not allow future features that are not in the past",'', True)

        # #model_conf['num_input_channels'] = len(ts.past_variables) + len(ts.cat_past_var) ##TODO check this
        # model_conf['prediction_channel_indices'] = [int(a) for a in list(np.where(np.isin(np.array(ts.past_variables),np.array(ts.target_variables)))[0] )]
        # model_conf['exogenous_channel_indices_cont'] =  [int(a) for a in list(np.where(np.isin(np.array(ts.past_variables),np.array(ts.future_variables)))[0])]
        # model_conf['exogenous_channel_indices_cat'] = [int(a) for a in list(np.where(np.isin(np.array(ts.cat_past_var),np.array(ts.cat_fut_var)))[0])]

    if conf.model.type in ['timestral','grouped_transformer','jepa']:
        ## for each future variable, its index among the past variables (-1 if past-only absent):
        ## Timestral then reads a shared variable as ONE known-future row (past + future values)
        model_conf['future_num_in_past'] = [ts.past_variables.index(v) if v in ts.past_variables else -1 for v in ts.future_variables]
        if conf.model.type in ['timestral','jepa']:
            model_conf['future_cat_in_past'] = [ts.cat_past_var.index(v) if v in ts.cat_past_var else -1 for v in ts.cat_fut_var]

    model = select_model(conf, model_conf, ts)
    if model is None:
        return 1000

    dirpath = os.path.join(conf.train_config.dirpath,'weights',conf.model.type,conf.ts.name, version)
    beauty_string(f'Model and weights will be placed and read from {dirpath}','info', VERBOSE)
    
    retrain = True
    if os.path.exists(os.path.join(dirpath,'model.pkl')):
        if conf.model.get('retrain',False):
            pass
        else:
            retrain = False
    if retrain is False:
        beauty_string(f'MODEL{ conf.model.type}-{conf.ts.name}-{conf.ts.version}  ALREADY TRAINED if you want to overwrite set model.retrain=True in the config ','block', True)
        ## TODO if a model is altready trained with a config I should save the testloss somewhere
        return 1000
    
    ##clean folders
    if  (os.path.exists(dirpath)) and (conf.model.get('restart',False) is False):
        shutil.rmtree(dirpath)
    if  os.path.exists(dirpath) is False:
        os.makedirs(dirpath,exist_ok=True)
    conf.train_config.dirpath = dirpath
    ts.set_model(model,config=dict(model_configs=model_conf,
                                    optim_config=conf.optim_config,
                                    scheduler_config =conf.scheduler_config ) )
    
    split_params = conf.split_params
    split_params['past_steps'] = model_conf['past_steps']
    split_params['future_steps'] = model_conf['future_steps']
    ##save now so we can use it during the trainin step (or use intermediate pth files)
    ts.dirpath = dirpath
    ts.losses = None
    ts.checkpoint_file_last = os.path.join(dirpath,'checkpoint.ckpt')
    ts.save(os.path.join(conf.train_config.dirpath,'model'))

    ##save the config for the comparison task before training so we can get predictions during the training procedure
    path = HydraConfig.get()['runtime']['config_sources'][1]['path']
    used_config = os.path.join(path,'config_used')
    if not os.path.exists(used_config):
        os.makedirs(used_config,exist_ok=True)

    tot_seconds = time.time()
    try:
        valid_loss = ts.train_model(split_params=split_params,**dict(conf.train_config))
        ok = True
    except Exception as _:
        beauty_string(traceback.format_exc(),'', True)
        ok = False
    if ok:
        ts.save(os.path.join(conf.train_config.dirpath,'model'))
        with open(os.path.join(used_config,selection+'.yaml'),'w') as f:
            f.write(OmegaConf.to_yaml(conf))
        beauty_string(f'FINISH TRAINING PROCEDURE in {((time.time()-tot_seconds)/60):.2f} minutes with loss = {(valid_loss):.2f}','block', VERBOSE)
    
    return valid_loss ##for optuna!    
        
if __name__ == '__main__': 
    train()
    if os.path.exists('outputs'):
        shutil.rmtree('outputs', ignore_errors=True)

