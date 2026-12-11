from dsipts import RNN, Chronos2, LinearTS, Persistent, D3VAE, DilatedConv, TFT, Informer,VVA,VQVAEA,CrossFormer,Autoformer,PatchTST,Diffusion,DilatedConvED,TIDE,ITransformer,TimeXER,beauty_string, TTM,Samformer,Duet, Simple,TimesNet,TimeKAN,ModernTCN,Timestral,GroupedTransformer,JEPA,Saturn
import numpy as np
from sklearn.metrics import mean_squared_error
import os

def rmse(x:np.array,y:np.array)->float:
    """custom RMSE avoinding nan

    Args:
        x (np.array): predicted
        y (np.array): real

    Returns:
        float: RMSE
    """
    x = x.astype(float)
    y = y.astype(float)
    idx = list(np.where(~np.isnan(x*y))[0])
    return np.sqrt(mean_squared_error(x[idx],y[idx]))

def mse(x:np.array,y:np.array)->float:
    """custom MSE avoinding nan

    Args:
        x (np.array): predicted
        y (np.array): real

    Returns:
        float: MSE
    """
    x = x.astype(float)
    y = y.astype(float)
    idx = list(np.where(~np.isnan(x*y))[0])
    return mean_squared_error(x[idx],y[idx])

def mape(x:np.array,y:np.array)->float:
    """custom mape avoinding nan

    Args:
        x (np.array): predicted
        y (np.array): real

    Returns:
        float: mape
    """
    x = x.astype(float)
    y = y.astype(float)
    idx = list(np.where(~np.isnan(x*y))[0])
    res = 100*np.abs((x[idx]-y[idx])/y[idx])
    res = res[np.isfinite(res)]
    return np.nanmean(res)


def select_model(conf, model_conf, ts):
    
    if conf.model.type == 'linear':
        model =  LinearTS(**model_conf,
                          optim_config = conf.optim_config,
                          scheduler_config =conf.scheduler_config,
                          verbose=ts.verbose )
        
    elif conf.model.type == 'rnn':
        model =  RNN(**model_conf,
                          optim_config = conf.optim_config,
                          scheduler_config =conf.scheduler_config,verbose=ts.verbose )  
        
    elif conf.model.type == 'dilated_conv':
        model =  DilatedConv(**model_conf,
                          optim_config = conf.optim_config,
                          scheduler_config =conf.scheduler_config,verbose=ts.verbose )      
    
    elif conf.model.type == 'persistent':
        #model_conf = {'future_steps':model_conf['future_steps'],
        #             'past_steps':model_conf['past_steps']}
        model =  Persistent(**model_conf,
                          optim_config = conf.optim_config,
                          scheduler_config =conf.scheduler_config,verbose=ts.verbose )
    elif conf.model.type == 'd3vae':

        model =  D3VAE(**model_conf,   optim_config = conf.optim_config,
                          scheduler_config =conf.scheduler_config,verbose=ts.verbose ) 
         
    elif conf.model.type == 'tft':
        model =  TFT(**model_conf,   optim_config = conf.optim_config,
                          scheduler_config =conf.scheduler_config,verbose=ts.verbose )  
        
        
    elif conf.model.type == 'vva':
        model =  VVA(**model_conf,   optim_config = conf.optim_config,
                          scheduler_config =conf.scheduler_config,verbose=ts.verbose )  
    elif conf.model.type == 'vqvae':
        model =  VQVAEA(**model_conf,   optim_config = conf.optim_config,
                          scheduler_config =conf.scheduler_config,verbose=ts.verbose )  
    elif conf.model.type == 'crossformer':
        model =  CrossFormer(**model_conf,   optim_config = conf.optim_config,
                          scheduler_config =conf.scheduler_config,verbose=ts.verbose )   
    elif conf.model.type == 'informer':
        ##gli servono, poi mette a 0 quelle che serve
        ts.future_variables +=ts.target_variables
        model_conf['future_channels']= len(ts.future_variables)
        model =  Informer(**model_conf,   optim_config = conf.optim_config,
                          scheduler_config =conf.scheduler_config,verbose=ts.verbose )  
    elif conf.model.type == 'autoformer':
        ##gli servono, poi mette a 0 quelle che serve
        ts.future_variables +=ts.target_variables
        model_conf['future_channels']= len(ts.future_variables)
        model =  Autoformer(**model_conf,   optim_config = conf.optim_config,
                          scheduler_config =conf.scheduler_config,verbose=ts.verbose )  
        
    elif conf.model.type == 'patchtst':
        model =  PatchTST(**model_conf,   optim_config = conf.optim_config,
                          scheduler_config =conf.scheduler_config,verbose=ts.verbose )  
    elif conf.model.type == 'diffusion':
        model =  Diffusion(**model_conf,   optim_config = conf.optim_config,
                          scheduler_config =conf.scheduler_config,verbose=ts.verbose )  
    elif conf.model.type == 'dilated_conv_ed':
        model =  DilatedConvED(**model_conf,   optim_config = conf.optim_config,
                          scheduler_config =conf.scheduler_config,verbose=ts.verbose )  
    elif conf.model.type == 'tide':
        model =  TIDE(**model_conf,   optim_config = conf.optim_config,
                          scheduler_config =conf.scheduler_config,verbose=ts.verbose )  
    elif conf.model.type == 'itransformer':
        model =  ITransformer(**model_conf,   optim_config = conf.optim_config,
                          scheduler_config =conf.scheduler_config,verbose=ts.verbose )  
    elif conf.model.type == 'timexer':
        model =  TimeXER(**model_conf,   optim_config = conf.optim_config,
                          scheduler_config =conf.scheduler_config,verbose=ts.verbose )  
    elif conf.model.type == 'ttm':
        model =  TTM(**model_conf,   optim_config = conf.optim_config,
                          scheduler_config =conf.scheduler_config,verbose=ts.verbose )
    elif conf.model.type == 'samformer':
        model =  Samformer(**model_conf,   optim_config = conf.optim_config,
                          scheduler_config =conf.scheduler_config,verbose=ts.verbose )
    elif conf.model.type == 'duet':
        model =  Duet(**model_conf,   optim_config = conf.optim_config,
                          scheduler_config =conf.scheduler_config,verbose=ts.verbose )
    elif conf.model.type == 'simple':
        model =  Simple(**model_conf,   optim_config = conf.optim_config,
                          scheduler_config =conf.scheduler_config,verbose=ts.verbose )
    elif conf.model.type == 'timesnet':
        model =  TimesNet(**model_conf,   optim_config = conf.optim_config,
                          scheduler_config =conf.scheduler_config,verbose=ts.verbose )
    elif conf.model.type == 'timekan':
        model =  TimeKAN(**model_conf,   
                         optim_config = conf.optim_config,
                         scheduler_config =conf.scheduler_config,
                         verbose=ts.verbose )
    elif conf.model.type == 'chronos2':
        model =  Chronos2(**model_conf, 
                          optim_config=conf.optim_config,
                          scheduler_config=conf.scheduler_config, 
                          verbose=ts.verbose )
    elif conf.model.type == 'moderntcn':
        model =  ModernTCN(**model_conf, 
                          optim_config=conf.optim_config,
                          scheduler_config=conf.scheduler_config, 
                          verbose=ts.verbose )
    elif conf.model.type == 'timestral':
        model =  Timestral(**model_conf, 
                          optim_config=conf.optim_config,
                          scheduler_config=conf.scheduler_config, 
                          verbose=ts.verbose )
    elif conf.model.type == 'grouped_transformer':
        model =  GroupedTransformer(**model_conf, 
                          optim_config=conf.optim_config,
                          scheduler_config=conf.scheduler_config, 
                          verbose=ts.verbose )
    elif conf.model.type == 'jepa':
        model =  JEPA(**model_conf, 
                          optim_config=conf.optim_config,
                          scheduler_config=conf.scheduler_config, 
                          verbose=ts.verbose )
    elif conf.model.type == 'saturn':
        model =  Saturn(**model_conf, 
                          optim_config=conf.optim_config,
                          scheduler_config=conf.scheduler_config, 
                          verbose=ts.verbose )
    else:
        model = None
        beauty_string(f"Not a valid model { conf.model.type}-{conf.ts.name}-{conf.ts.version}",'block',ts.verbose)
        
    return model

def check_split_parameters(conf):
    if conf.model in['autoformer','informer']:
        assert conf.split_params.keep_entire_seq_while_shifting is True
        


def load_model(ts,conf):
    loaded = True
    if conf.model.type == 'linear':
        ts.load(LinearTS,os.path.join(conf.train_config.dirpath,'model'),load_last=conf.inference.load_last)
    elif conf.model.type == 'rnn':
        ts.load(RNN,os.path.join(conf.train_config.dirpath,'model'),load_last=conf.inference.load_last)
    elif conf.model.type == 'persistent':
        ts.load(Persistent,os.path.join(conf.train_config.dirpath,'model'),load_last=conf.inference.load_last)
    elif conf.model.type == 'd3vae':
        ts.load(D3VAE,os.path.join(conf.train_config.dirpath,'model'),load_last=conf.inference.load_last)
    elif conf.model.type == 'dilated_conv':
        ts.load(DilatedConv,os.path.join(conf.train_config.dirpath,'model'),load_last=conf.inference.load_last)
    elif conf.model.type == 'tft':
        ts.load(TFT,os.path.join(conf.train_config.dirpath,'model'),load_last=conf.inference.load_last)
    elif conf.model.type == 'informer':
        ts.load(Informer,os.path.join(conf.train_config.dirpath,'model'),load_last=conf.inference.load_last)
    elif conf.model.type == 'vva':
        ts.load(VVA,os.path.join(conf.train_config.dirpath,'model'),load_last=conf.inference.load_last)
    elif conf.model.type == 'vqvae':
        ts.load(VQVAEA,os.path.join(conf.train_config.dirpath,'model'),load_last=conf.inference.load_last)
    elif conf.model.type == 'crossformer':
        ts.load(CrossFormer,os.path.join(conf.train_config.dirpath,'model'),load_last=conf.inference.load_last)
    elif conf.model.type == 'autoformer':
        ts.load(Autoformer,os.path.join(conf.train_config.dirpath,'model'),load_last=conf.inference.load_last)
    elif conf.model.type == 'patchtst':
        ts.load(PatchTST,os.path.join(conf.train_config.dirpath,'model'),load_last=conf.inference.load_last)
    elif conf.model.type == 'diffusion':
        ts.load(Diffusion,os.path.join(conf.train_config.dirpath,'model'),load_last=conf.inference.load_last)  
    elif conf.model.type == 'dilated_conv_ed':
        ts.load(DilatedConvED,os.path.join(conf.train_config.dirpath,'model'),load_last=conf.inference.load_last)
    elif conf.model.type == 'tide':
        ts.load(TIDE,os.path.join(conf.train_config.dirpath,'model'),load_last=conf.inference.load_last)
    elif conf.model.type == 'itransformer':
        ts.load(ITransformer,os.path.join(conf.train_config.dirpath,'model'),load_last=conf.inference.load_last)
    elif conf.model.type == 'timexer':
        ts.load(TimeXER,os.path.join(conf.train_config.dirpath,'model'),load_last=conf.inference.load_last)
    elif conf.model.type == 'ttm':
        ts.load(TTM,os.path.join(conf.train_config.dirpath,'model'),load_last=conf.inference.load_last)
    elif conf.model.type == 'samformer':
        ts.load(Samformer,os.path.join(conf.train_config.dirpath,'model'),load_last=conf.inference.load_last)
    elif conf.model.type == 'duet':
        ts.load(Duet,os.path.join(conf.train_config.dirpath,'model'),load_last=conf.inference.load_last)
    elif conf.model.type == 'simple':
        ts.load(Simple,os.path.join(conf.train_config.dirpath,'model'),load_last=conf.inference.load_last)
    elif conf.model.type == 'timesnet':
        ts.load(TimesNet,os.path.join(conf.train_config.dirpath,'model'),load_last=conf.inference.load_last)
    
    elif conf.model.type == 'timekan':
        ts.load(TimeKAN,os.path.join(conf.train_config.dirpath,'model'),load_last=conf.inference.load_last)
    elif conf.model.type == 'chronos2':
        ts.load(Chronos2, os.path.join(conf.train_config.dirpath,'model'), load_last=conf.inference.load_last)
        
    elif conf.model.type == 'moderntcn':
        ts.load(ModernTCN, os.path.join(conf.train_config.dirpath,'model'), load_last=conf.inference.load_last)
    elif conf.model.type == 'timestral':
        ts.load(Timestral, os.path.join(conf.train_config.dirpath,'model'), load_last=conf.inference.load_last)
    elif conf.model.type == 'grouped_transformer':
        ts.load(GroupedTransformer, os.path.join(conf.train_config.dirpath,'model'), load_last=conf.inference.load_last)
    elif conf.model.type == 'jepa':
        ts.load(JEPA, os.path.join(conf.train_config.dirpath,'model'), load_last=conf.inference.load_last)
    elif conf.model.type == 'saturn':
        ts.load(Saturn, os.path.join(conf.train_config.dirpath,'model'), load_last=conf.inference.load_last)
    else:
        beauty_string('NO VALID MODEL FOUND','block',ts.verbose)
        loaded=False
    return loaded