import numpy as np
import plotly.express as px
import pandas as pd
from typing import List, Tuple
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder
from sklearn.preprocessing import * 
from torch.utils.data import DataLoader
from .utils import extend_time_df,MetricsCallback, MyDataset, LazyDataset, ActionEnum,beauty_string
from torch.utils.data.sampler import WeightedRandomSampler
import os
os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"

try:

    #new version of lightning
    from lightning.pytorch.callbacks import ModelCheckpoint
    import lightning.pytorch as pl
    from ..models.base_v2 import Base
    beauty_string('V2','block',True)
    OLD_PL = False
except:
    ## older version of lightning
    from pytorch_lightning.callbacks import ModelCheckpoint
    import pytorch_lightning as pl
    if pl.__version__>='2.0.0':
        from ..models.base_v2 import Base
        beauty_string('V2','block',True)
        OLD_PL = False
    else:
        from ..models.base import Base
        beauty_string('V1','block',True)
        OLD_PL = True
        
from pytorch_lightning.callbacks.early_stopping import EarlyStopping


from typing import Union
import os
import torch
import pickle
from datetime import datetime
from ..models.utils import weight_init_zeros,weight_init
import logging 
from .modifiers import *
disable_aim = True

if disable_aim is False:
    from aim.pytorch_lightning import AimLogger
import time

##starting_point keys computed from the time column (so they work even when the same name is a categorical column)
TIME_STARTING_POINT = {
    'hour': lambda t: t.dt.hour.values,
    'minute': lambda t: t.dt.minute.values,
    'dow': lambda t: t.dt.weekday.values,
    'month': lambda t: t.dt.month.values,
}


def _stack_as(samples: list, dtype) -> np.ndarray:
    """np.stack(samples).astype(dtype) without the full-size intermediate copy: the output is allocated once in its
    final dtype and filled window by window (same values and casting as astype), so the peak RAM is the final size."""
    if len(samples) == 0:
        return np.stack(samples)  # same error as before
    out = np.empty((len(samples),) + np.shape(samples[0]), dtype=dtype)
    for k, a in enumerate(samples):
        out[k] = a
    return out




debug_prediction = False

class DummyScaler:
    def __init__(self):
        pass
    def fit(self,x):
        pass
    def transform(self,x):
        return x
    def inverse_transform(self,x):
        return x
    def fit_transform(self,x):
        return x
    

pd.options.mode.chained_assignment = None 
log = logging.getLogger(__name__)
log.addHandler(logging.NullHandler())      
      
      
class Categorical():
    
    def __init__(self,name:str, frequency: int,duration: List[int], classes: int, action: ActionEnum,  level: List[float]):
        """Class for generating toy categorical data

        Args:
            name (str): name of the categorical signal
            frequency (int): frequency of the signal
            duration (List[int]): duration of each class
            classes (int): number of classes
            action (str): one between additive or multiplicative
            level (List[float]): intensity of each class

        """

        self.name = name 
        self.frequency = frequency
        self.duration = duration
        self.classes = classes
        self.action = action
        self.level = level
        self.validate()

    def validate(self):
        """Validate, maybe there will be other checks in the future
        
        :meta private:
        """
        if len(self.level) == self.classes:
            pass
        else:
            raise ValueError("Length must match")
    
    def generate_signal(self,length:int)->None:
        """Generate the resposne signal

        Args:
            length (int): length of the signal
        """
        if self.action  == 'multiplicative':
            signal = np.ones(length)
        elif self.action == 'additive':
            signal = np.zeros(length)
        classes = []    
        _class = 0
        _level = self.level[0]
        _duration = self.duration[0]

        count = 0
        count_freq = 0
        for i in range(length):
            if count_freq%self.frequency == 0:
                signal[i] = _level
                classes.append(_class)
                count+=1
                if count == _duration:
                    #change class
                    count = 0
                    _class+=1
                    count_freq+= _duration
                    _class = _class%self.classes
                    _level = self.level[_class]
                    _duration = self.duration[_class]

                   
            else:
                classes.append(-1)
                count_freq+=1
        
        self.classes_array = classes
        self.signal_array = signal
        
    def plot(self)->None:
        """Plot the series
        """
        tmp = pd.DataFrame({'time':range(len(self.classes_array)),'signal':self.signal,'class':self.classes_array})
        fig = px.scatter(tmp,x='time',y='signal',color='class',title=self.name)
        fig.show()

 
class TimeSeries():
    
    def __init__(self,name:str,stacked:bool=False,global_forecaster:bool=False):
        """Class for generating time series object. If you don't have any time series you can build one fake timeseries using some helping classes (Categorical for instance).


        Args:
            name (str): name of the series
            stacked (bool): if true it is a stacked model
            global_forecaster (bool): how the `group` column of `load_signal` is used. False (default, LOCAL forecaster):
                the group is also a categorical past/future input, so the model can learn one embedding per series;
                it only makes sense if the series to forecast are the ones seen in training. True (GLOBAL forecaster):
                the group is NOT an input; it is still used to build the samples (windows never cross two series) and,
                with normalize_per_group, to scale each series. Use it when the model must forecast series never seen
                in training.
                
        Usage:
            For example we can generate a toy timeseries:\n
            - add a multiplicative categorical feature (weekly)\n
            >>> settimana = Categorical('settimanale',1,[1,1,1,1,1,1,1],7,'multiplicative',[0.9,0.8,0.7,0.6,0.5,0.99,0.99])\n
            - an additive montly feature (here a year is composed by 5 months)\n
            >>> mese = Categorical('mensile',1,[31,28,20,10,33],5,'additive',[10,20,-10,20,0])\n
            - a spotted categorical variable that happens every 100 days and lasts 1 day\n
            >>> spot = Categorical('spot',100,[7],1,'additive',[10])\n
            >>> ts = TimeSeries('prova')\n
            >>> ts.generate_signal(length = 5000,categorical_variables = [settimana,mese,spot],noise_mean=1,type=0) ##we can add also noise\n
            >>> ts.plot()\n
        """
        self.is_trained = False
        self.name = name
        self.stacked = stacked
        self.verbose = True
        self.group = None
        self.global_forecaster = global_forecaster
        if global_forecaster:
            beauty_string('GLOBAL forecaster: the group column (if any) is used to build the samples but it is NOT a categorical input of the model','info',True)
        else:
            beauty_string('LOCAL forecaster (default): the group column (if any) is also a categorical input of the model. Use TimeSeries(..., global_forecaster=True) to forecast series not seen in training','info',True)
    
    def __str__(self) -> str:
        return f"Timeseries named {self.name} of length {self.dataset.shape[0]}.\n Categorical variable: {self.cat_var},\n Future variables: {self.future_variables},\n Past variables: {self.past_variables},\n Target variables: {self.target_variables} \n With {'no group' if self.group is None else self.group+' as group' }"
    
    def __repr__(self) -> str:
        return f"Timeseries named {self.name} of length {self.dataset.shape[0]}.\n Categorical variable: {self.cat_var},\n Future variables: {self.future_variables},\n Past variables: {self.past_variables},\n Target variables: {self.target_variables}\n With {'no group' if self.group is None else self.group+' as group' }"
    
    def set_verbose(self,verbose:bool):
        self.verbose = verbose
        
    def _generate_base(self,length:int,type:int=0)-> None:
        """Generate a basic timeseries 

        Args:
            length (int): length
            type (int, optional): Type of the generated timeseries. Defaults to 0.
        """
        if type==0:
            self.base_signal = 10*np.cos(np.arange(length)/(2*np.pi*length/100))
            self.out_vars = 1
        else:
            beauty_string('Please implement your own method','block',True)
        """
        
        """    
    
    def generate_signal(self,length:int=5000,categorical_variables:List[Categorical]=[],noise_mean:int=1,type:int=0)->None:
        """This will generate a syntetic signal with a selected length, a noise level and some categorical variables. The additive series are added at the end while the multiplicative series acts on the original signal
        The TS structure will be populated

        Args:
            length (int, optional): length of the signal. Defaults to 5000.
            categorical_variables (List[Categorical], optional): list of Categorical variables. Defaults to [].
            noise_mean (int, optional): variance of the noise to add at the end. Defaults to 1.
            type (int, optional): type of the timeseries (only type=0 available right now). Defaults to 0.
        """
        
       
        dataset = pd.DataFrame({'time':range(length)})
        self._generate_base(length,type)
        signal = self.base_signal.copy()
        tot = None
        self.cat_var = []
        for c in categorical_variables:
            c.generate_signal(length)
            _signal = c.signal_array
            classes = c.classes_array
            dataset[c.name] = classes
            self.cat_var.append(c.name)
            if c.action=='multiplicative':
                signal*=_signal
            else:
                if tot is None:
                    additive = _signal
                else:
                    additive+=_signal
        signal+=additive
        dataset['signal'] = signal + noise_mean*np.random.randn(len(signal))
        self.dataset = dataset
        
        
        self.past_variables = ['signal']
        self.future_variables = []
        self.target_variables = ['signal']
        self.num_var = list(set(self.past_variables).union(set(self.future_variables)).union(set(self.target_variables)))
        self.num_var = list(np.sort(self.num_var))
        
    def enrich(self,dataset,columns):
        try:
            if columns =='hour':
                dataset[columns] = dataset.time.dt.hour
            elif columns=='dow':
                dataset[columns] = dataset.time.dt.weekday
            elif columns=='month':
                dataset[columns] = dataset.time.dt.month
            elif columns=='minute':
                dataset[columns] = dataset.time.dt.minute
            else:
                if columns  not in dataset.columns:
                    beauty_string(f'I can not automatically enrich column {columns}. Please contact the developers or add it manually to your dataset.','section',True)
        except:
            beauty_string(f'I can not automatically enrich column {columns}. Probably not a temporal index.','section',True)

    def load_signal(self,data:pd.DataFrame,
                    enrich_cat:List[str] = [],
                    past_variables:List[str]=[],
                    future_variables:List[str]=[],
                    target_variables:List[str]=[],
                    cat_past_var:List[str]=[],
                    cat_fut_var:List[str]=[],
                    check_past:bool=True,
                    group:Union[None,str]=None,
                    check_holes_and_duplicates:bool=True,
                    silly_model:bool=False,
                    sampler_weights:Union[None,str]=None,
                    loss_weights:Union[None,str]=None)->None:
        """ This is a crucial point in the data structure. We expect here to have a dataset with time as timestamp.
            There are some checks:
                1- the duplicates will be removed taking the first instance
                
                2- the frequency will the inferred taking the minumum time distance between samples
               
                3- the dataset will be filled completing the missing timestamps

        Args:
            data (pd.DataFrame): input dataset the column indicating the time must be called `time`
            enrich_cat (List[str], optional): it is possible to let this function enrich the dataset for example adding the standard columns: hour, dow, month and minute. Defaults to [].
            past_variables (List[str], optional): list of column names of past variables not available for future times . Defaults to [].
            future_variables (List[str], optional): list of future variables available for tuture times. Defaults to [].
            target_variables (List[str], optional): list of the target variables. They will added to past_variables by default unless `check_past` is false. Defaults to [].
            cat_past_var (List[str], optional): list of the past categorical variables. Defaults to [].
            cat_future_var (List[str], optional): list of the future categorical variables. Defaults to [].
            check_past (bool, optional): see `target_variables`. Defaults to True.
            group (str or None, optional): if not None the 
            time serie dataset is considered composed by omogeneus timeseries coming from different realization (for example point of sales, cities, locations) and the relative series are not splitted during the sample generation. With a LOCAL forecaster (TimeSeries default) it is also added to the categorical past/future variables; with TimeSeries(..., global_forecaster=True) it is not an input of the model. Defaults to None
            check_holes_and_duplicates (bool, optional): if False duplicates or holes will not checked, the dataloader can not correctly work, disable at your own risk. Defaults True
            silly_model (bool, optional): if True, target variables will be added to the pool of the future variables. This can be useful to see if information passes throught the decoder part of your model (if any)
            sampler_weights  group (str or None, optional): if it is a column name it will be used as weight for the sampler. Careful that the weight of the sample is the weight value of the fist target value (index)
            loss_weights (str or None, optional): name of a column used as loss weight of each target point: every future step of a sample is weighted by the value of this column at that time (applied to all the targets, multiplied by the model horizon_weights, NOT normalised). It is not an input of the model and it is not scaled. It must be finite and non-negative on the targets of the samples that are kept (samples with NaN in the past context or in the targets are dropped as usual, whatever the weight). It weights both the training and the validation loss (so the best epoch too) and works with quantiles, crps, l1 and mse. Use 0 to exclude a point from the loss while keeping its value in the inputs. Defaults to None.
        """
        
        ##copies: the lists are modified below and the defaults are mutable (the group used to stick to the default list)
        cat_past_var = list(cat_past_var)
        cat_fut_var = list(cat_fut_var)
        dataset = data.copy()
        dataset.sort_values(by='time',inplace=True)
        
        if check_holes_and_duplicates:
            beauty_string('I will drop duplicates, I dont like them','section',self.verbose)
            dataset.drop_duplicates(subset=['time'] if group is None else [group,'time'],  keep='first', inplace=True, ignore_index=True)
            
            if group is None:
                differences = dataset.time.diff()[1:]
            else:
                differences = dataset[dataset[group]==dataset[group].unique()[0]].time.diff()[1:]
                
            if isinstance(dataset.time[0], datetime):
                freq = pd.to_timedelta(differences.min())   
            else:
                if int(dataset.time[0])==dataset.time[0]: ##ONLY THINK THAT WORKS IN GENERAL
                    freq = int(differences.min())
                else:
                    raise TypeError("time must be integer or datetime")
            self.freq = freq 
                        
            if differences.nunique()>1:
                beauty_string("There are holes in the dataset i will try to extend the dataframe inserting NAN",'info',self.verbose)
                beauty_string(f'Detected minumum frequency: {freq}','section',self.verbose)
                dataset = extend_time_df(dataset,freq,group).merge(dataset,how='left')
        else:
            beauty_string("I will compute the frequency as minimum of the time difference",'info',self.verbose)
            self.freq =  dataset.time.diff()[1:].min()
            if isinstance(dataset.time.dtype, datetime):
                self.freq = pd.to_timedelta(self.freq)   
                            
        assert len(target_variables)>0, 'Provide at least one column for target'
        assert 'time'  in dataset.columns, 'The temporal column must be called time'
        if set(target_variables).intersection(set(past_variables))!= set(target_variables): 
            if check_past:
                beauty_string('I will update past column adding all target columns, if you want to avoid this beahviour please use check_pass as false','info',self.verbose)
                past_variables = list(set(past_variables).union(set(target_variables)))
                past_variables = list(np.sort(past_variables))
        self.cat_past_var = cat_past_var
        self.cat_fut_var = cat_fut_var

        self.group = group 
        if group is not None and getattr(self, 'global_forecaster', False):
            ##global forecaster: the group only defines the series (samples, per-group scaling), it is not an input
            if group in cat_past_var or group in cat_fut_var:
                beauty_string(f'GLOBAL forecaster: {group} removed from the categorical past/future variables','info',self.verbose)
            self.cat_past_var = [c for c in cat_past_var if c != group]
            self.cat_fut_var = [c for c in cat_fut_var if c != group]
        elif group is not None:
            if group not in cat_past_var:
                beauty_string(f'I will add {group} to the categorical past/future variables','info',self.verbose)
                self.cat_past_var.append(group)
            if group not in cat_fut_var:
                beauty_string(f'I will add {group} to the categorical past/future variables','info',self.verbose)
                self.cat_fut_var.append(group)   
                
        self.enrich_cat = enrich_cat
        for c in enrich_cat:
            self.cat_past_var = list(set(self.cat_past_var+[c]))
            self.cat_fut_var = list(set(self.cat_fut_var+[c]))  
            if c in dataset.columns:
                beauty_string(f'Categorical {c} already present, it will be added to categorical variable but not call the enriching function','info',self.verbose) 
            else:
                self.enrich(dataset,c)
        self.cat_past_var = list(np.sort(self.cat_past_var))
        self.cat_fut_var = list(np.sort(self.cat_fut_var))
        
        self.cat_var = list(set(self.cat_past_var+self.cat_fut_var)) ## all categorical data
        self.cat_var = list(np.sort(self.cat_var))
        self.dataset = dataset
        self.past_variables = past_variables
        self.future_variables = future_variables

        # check future_variables is a subset of past_variables
        target_set = set(target_variables)
        past_set = set(self.past_variables) - target_set
        future_set = set(self.future_variables)
        cat_set = set(self.cat_var)
        self.if_shared_past_fut_variables = future_set.issubset(past_set)

        # 1. Past-Only (Numerical & Categorical)
        self.past_only_num = [v for v in past_set if v not in future_set and v not in cat_set]
        self.past_only_cat = [v for v in past_set if v not in future_set and v in cat_set]
        
        # # 2. Shared (Common to Past & Future)
        # self.shared_num = [v for v in past_set.intersection(future_set) if v not in cat_set]
        # self.shared_cat = [v for v in past_set.intersection(future_set) if v in cat_set]
        
        # extract past-only variables
        past_only_covariates_no_target = set(self.past_variables).difference(set(self.future_variables)) - set(target_variables)
        self.past_only_covariates_no_target = past_only_covariates_no_target

        self.target_variables = target_variables
        self.out_vars = len(target_variables)
        self.num_var = list(set(self.past_variables).union(set(self.future_variables)).union(set(self.target_variables)))
        self.num_var = list(np.sort(self.num_var))
        if silly_model:
            beauty_string('YOU ARE TRAINING A SILLY MODEL WITH THE TARGETS IN THE INPUTS','section',self.verbose) 
            self.future_variables+=self.target_variables
        self.sampler_weights = sampler_weights
        if loss_weights is not None:
            assert loss_weights in dataset.columns, f'loss_weights column {loss_weights} not in the dataset'
            used = set(self.past_variables)|set(self.future_variables)|set(self.target_variables)|set(self.cat_var)|{'time'}
            assert loss_weights not in used, f'loss_weights column {loss_weights} can not be also a variable of the model (copy it into another column if you need it as input too)'
            beauty_string(f'Using the column {loss_weights} as loss weights','info',self.verbose)
        self.loss_weights = loss_weights
    
    def plot(self):
        """  
        Easy way to control the loaded data
        Returns:
            plotly.graph_objects._figure.Figure: figure of the target variables
        """
      
        beauty_string('Plotting only target variables','block',self.verbose)
        if self.group is None:
            tmp = self.dataset[['time']+self.target_variables].melt(id_vars=['time'])
            fig = px.line(tmp,x='time',y='value',color='variable',title=self.name)
            fig.show()
        else:
            tmp = self.dataset[['time',self.group]+self.target_variables].melt(id_vars=['time',self.group])
            fig = px.line(tmp,x='time',y='value',color='variable',title=self.name,facet_row=self.group)
            fig.show()
        return fig
    
    logging.getLogger("lightning").setLevel(logging.CRITICAL)
    logging.getLogger("lightning.pytorch").setLevel(logging.CRITICAL)
    logging.getLogger("lightning.pytorch.utilities.rank_zero").setLevel(logging.CRITICAL)
    logging.getLogger("lightning.pytorch.trainer").setLevel(logging.CRITICAL)
    
    def create_data_loader(self,data:pd.DataFrame,
                           past_steps:int,
                           future_steps:int,
                           shift:int=0,
                           keep_entire_seq_while_shifting:bool=False,
                           starting_point:Union[None,dict]=None,
                           skip_step:int=1,
                           is_inference:bool=False,
                           continual_learning_fraction:Union[None,float]=None,
                           lazy:bool=False,
                           )->Union[MyDataset,LazyDataset]:
        """ Create the dataset for the training/inference step

        Args:
            data (pd.DataFrame): input dataset, usually a subset of self.data
            past_steps (int): past context length
            future_steps (int): future lags to predict
            shift (int, optional): if >0 the future input variables will be shifted (categorical and numerical). For example for attention model it is better to start with a know value of y and use it during the process. Defaults to 0.
            keep_entire_seq_while_shifting (bool, optional): if the dataset is shifted, you may want the future data be of length future_step+shift (like informer), default false
            starting_point (Union[None,dict], optional): keep a sample only if its first future step matches ALL the given values, e.g. {'hour':0,'minute':0} for forecasts issued at 00:00. hour, minute, dow and month are read from the time column; other keys must be non categorical columns of the dataset. Defaults to None.
            skip_step (int, optional): list of the categortial variables (same for past and future). Usual there is a skip of one between two saples but for debugging  or training time purposes you can skip some samples. Defaults to 1.
            lazy (bool, optional): if True the windows are not copied: each group's (normalized) arrays are stored once
                and the samples are cut on the fly (`LazyDataset`, same batches as `MyDataset`). Memory ~ the data instead
                of ~ n_samples x (past_steps + future_steps). The modifiers are not supported. Defaults to False.
        Returns:
            MyDataset: class that extends torch.utils.data.Dataset (see utils)
                keys of a batch:
                y : the target variable(s)
                x_num_past: the numerical past variables
                x_num_future: the numerical future variables
                x_cat_past: the categorical past variables
                x_cat_future: the categorical future variables
                idx_target: index of target features in the past array
        """
        beauty_string('Creating data loader','block',self.verbose)

        if getattr(self.model, "need_shared_past_fut_variables", False):
            assert self.if_shared_past_fut_variables, (
                f"Model {self.model.__class__.__name__} requires shared past/future variables."
            )

        x_num_past_samples = []
        x_num_future_samples = []
        x_cat_past_samples = []
        x_cat_future_samples = []
        y_samples = []
        t_samples = []
        g_samples = []
        sampler_weights_samples = []
        ##per target point loss weights (load_signal(loss_weights=...)); not used at inference (no loss there,
        ##and the future targets, hence their weights, may be unknown)
        loss_weights = None if is_inference else getattr(self, 'loss_weights', None)
        if loss_weights is not None:
            assert loss_weights in data.columns, f'loss_weights column {loss_weights} not in the data'
        loss_weights_samples = []
        
        if starting_point is not None:
            for kk in starting_point.keys():
                ##hour/minute/dow/month are read from the time column (their categorical columns get encoded below)
                if kk not in TIME_STARTING_POINT:
                    assert kk not in self.cat_var, beauty_string(f'CAN NOT USE FEATURE {kk} as starting point it may have a different value due to the normalization step, please add a second column with a suitable name','info',True)

        ##overwrite categorical columns
        for c in self.cat_var:
            self.enrich(data,c)

        if self.group is None:
            data['_GROUP_'] = '1'
        else:
            data['_GROUP_'] = data[self.group].values
            
            
        if self.normalize_per_group:
            tot = []
            groups = data[self.group].unique()
            
            data[self.group] = self.scaler_cat[self.group].transform(data[self.group].to_numpy().reshape(-1,1)).flatten()
            
            for group in groups:
                tmp = data[data['_GROUP_']==group].copy()
                
                for c in self.num_var:
                    tmp[c] = self.scaler_num[f'{c}_{group}'].transform(tmp[c].to_numpy().reshape(-1,1)).flatten()
                for c in self.cat_var:      
                    if c!=self.group:                         
                        tmp[c] = self.scaler_cat[f'{c}_{group}'].transform(tmp[c].to_numpy().reshape(-1,1)).flatten()
                tot.append(tmp)
            data = pd.concat(tot,ignore_index=True)
        else:
            for c in self.cat_var:
                data[c] = self.scaler_cat[c].transform(data[c].to_numpy().reshape(-1,1)).flatten()
            for c in self.num_var: 
                data[c] = self.scaler_num[c].transform(data[c].to_numpy().reshape(-1,1)).flatten()

        if self.stacked:
            skip_stacked = future_steps*future_steps-future_steps
        else:
            skip_stacked = 0

        if getattr(self.model, "need_ordered_variables", False):
            ##past-only variables first, then the shared ones IN THE SAME ORDER AS THE FUTURE ONES: the model pairs the
            ##k-th shared past column with the k-th future column (e.g. Chronos2 pads the future on the left).
            ##load_signal sorts the past variables but not the future ones, so sorting alone misaligned them.
            priority_past_num = set(self.past_only_num)
            shared = [v for v in self.future_variables if v in self.past_variables]
            rest = [v for v in self.past_variables if v not in shared]
            rest.sort(key=lambda x: x not in priority_past_num)  # False goes before True
            self.past_variables = rest + shared
            self.model.n_past_only_num_vars = len(set(self.past_only_num))

            priority_past_cat = set(self.past_only_cat)
            shared_cat = [v for v in self.cat_fut_var if v in self.cat_past_var]
            rest_cat = [v for v in self.cat_past_var if v not in shared_cat]
            rest_cat.sort(key=lambda x: x not in priority_past_cat)
            self.cat_past_var = rest_cat + shared_cat
            self.model.n_past_only_cat_vars = len(set(self.past_only_cat))

        idx_target = [] # save index where target is in past
        for c in self.target_variables:
            if c in self.past_variables:
                idx_target.append(self.past_variables.index(c))
            
        idx_target_future = []
        for c in self.target_variables:
            if c in self.future_variables:
                idx_target_future.append(self.future_variables.index(c))    
        if len(idx_target_future)==0:
            idx_target_future = None

        lazy_arrays, lazy_labels, lazy_gid, lazy_pos = [], [], [], []
        for group in data['_GROUP_'].unique():
            tmp = data[data['_GROUP_']==group]
            groups = tmp['_GROUP_'].values  
            t = tmp.time.values 

            x_num_past = tmp[self.past_variables].values
            if len(self.future_variables)>0:
                x_num_future = tmp[self.future_variables].values
            if len(self.cat_past_var)>0:
                x_past_cat = tmp[self.cat_past_var].values
            if len(self.cat_fut_var)>0:
                x_fut_cat = tmp[self.cat_fut_var].values

            y_target = tmp[self.target_variables].values
            if self.sampler_weights is not None:
                sampler_weights = tmp[self.sampler_weights].values.flatten()
            if loss_weights is not None:
                w_point = tmp[loss_weights].values.astype(np.float32).flatten()
        
            if starting_point is not None:
                ##every key must match on the first future step, e.g. {'hour':0,'minute':0} = forecasts issued at 00:00
                check = np.ones(len(tmp), dtype=bool)
                for kk, vv in starting_point.items():
                    values = TIME_STARTING_POINT[kk](tmp.time) if kk in TIME_STARTING_POINT else tmp[kk].values
                    check &= np.asarray(values) == vv
            else:
                check = [True]*len(y_target)

            if lazy:
                ##the group's arrays, stored once, in the dtypes of the stacked samples (see the casts below)
                g_lazy = len(lazy_arrays)
                arr = {'y': y_target.astype(np.float32), 'x_num_past': x_num_past.astype(np.float32), 't': t}
                if len(self.cat_past_var)>0:
                    arr['x_cat_past'] = x_past_cat.astype(np.int32)
                if len(self.cat_fut_var)>0:
                    arr['x_cat_future'] = x_fut_cat.astype(np.int32)
                if len(self.future_variables)>0:
                    arr['x_num_future'] = x_num_future.astype(np.float32)
                if loss_weights is not None:
                    arr['loss_weights'] = w_point
                n_before = len(lazy_pos)

            for i in range(past_steps,tmp.shape[0]-future_steps-skip_stacked,skip_step):
                if check[i]:

                    if len(self.future_variables)>0:
                        if keep_entire_seq_while_shifting:
                            xx = x_num_future[i-shift+skip_stacked:i+future_steps+skip_stacked].mean()
                        else:
                            xx = x_num_future[i-shift+skip_stacked:i+future_steps-shift+skip_stacked].mean()
                    else:
                        xx = 0.0
                    if is_inference is False:
                        xx+=y_target[i+skip_stacked:i+future_steps+skip_stacked].min()
                    
                    if np.isfinite(x_num_past[i-past_steps:i].min()  + xx):
                        if lazy:
                            lazy_gid.append(g_lazy)
                            lazy_pos.append(i)
                            if self.sampler_weights is not None:
                                sampler_weights_samples.append(sampler_weights[i+skip_stacked])
                            continue
                        x_num_past_samples.append(x_num_past[i-past_steps:i])
                        if len(self.future_variables)>0:
                            if keep_entire_seq_while_shifting:
                                x_num_future_samples.append(x_num_future[i-shift+skip_stacked:i+future_steps+skip_stacked])
                            else:
                                x_num_future_samples.append(x_num_future[i-shift+skip_stacked:i+future_steps-shift+skip_stacked])
                        if len(self.cat_past_var)>0:
                            x_cat_past_samples.append(x_past_cat[i-past_steps:i])
                        if len(self.cat_fut_var)>0:
                            if keep_entire_seq_while_shifting:
                                x_cat_future_samples.append(x_fut_cat[i-shift+skip_stacked:i+future_steps+skip_stacked])
                            else:
                                x_cat_future_samples.append(x_fut_cat[i-shift+skip_stacked:i+future_steps-shift+skip_stacked])
                        
                        y_samples.append(y_target[i+skip_stacked:i+future_steps+skip_stacked])
                        if self.sampler_weights is not None:
                            sampler_weights_samples.append(sampler_weights[i+skip_stacked])
                        if loss_weights is not None:
                            loss_weights_samples.append(w_point[i+skip_stacked:i+future_steps+skip_stacked])
                        t_samples.append(t[i+skip_stacked:i+future_steps+skip_stacked])
                        g_samples.append(groups[i])

            if lazy and len(lazy_pos)>n_before:  ##keep only the groups with at least one sample
                if self.stacked:
                    arr['x_num_past'][:] = 0  ##as below (the kept windows are finite)
                lazy_arrays.append(arr)
                lazy_labels.append(groups[0])

        if lazy:
            return self._lazy_dataset(lazy_arrays, lazy_labels, lazy_gid, lazy_pos, sampler_weights_samples,
                                      loss_weights, past_steps, future_steps, shift, skip_stacked,
                                      keep_entire_seq_while_shifting, idx_target, idx_target_future,
                                      continual_learning_fraction)
    
        if len(self.future_variables)>0:
            try:
                x_num_future_samples = _stack_as(x_num_future_samples, np.float32)
            except Exception as e:
                beauty_string('WARNING x_num_future_samples is empty and it should not','info',True)
        
        y_samples = np.stack(y_samples)
        if self.sampler_weights is not None:
            sampler_weights_samples = np.stack(sampler_weights_samples)
        t_samples = np.stack(t_samples)   
        g_samples = np.stack(g_samples)

        if len(self.cat_past_var)>0:
            x_cat_past_samples = _stack_as(x_cat_past_samples, np.int32)
        if len(self.cat_fut_var)>0:
            x_cat_future_samples = _stack_as(x_cat_future_samples, np.int32)
        ##filled directly in float32: stacking in float64 and then casting needed ~5x the final RAM
        x_num_past_samples = _stack_as(x_num_past_samples, np.float32)
        if self.stacked:
            x_num_past_samples[:] = 0  ##was x_num_past*0 (the kept windows are finite)
        dd = {'y':y_samples.astype(np.float32),
              'x_num_past':x_num_past_samples}
        if len(self.cat_past_var)>0:
            dd['x_cat_past'] = x_cat_past_samples
        if len(self.cat_fut_var)>0:
            dd['x_cat_future'] = x_cat_future_samples
        if len(self.future_variables)>0:
            dd['x_num_future'] = x_num_future_samples.astype(np.float32)
        if loss_weights is not None:
            lw = np.stack(loss_weights_samples).astype(np.float32)
            bad = ~(np.isfinite(lw) & (lw>=0))
            assert not bad.any(), f'loss_weights column {loss_weights}: {int(bad.sum())} non finite or negative values on the targets of the kept samples'
            dd['loss_weights'] = lw
        if self.sampler_weights is not None:
            dd['sampler_weights'] = sampler_weights_samples.astype(np.float32)
        else:
            dd['sampler_weights'] = np.ones(len(y_samples)).astype(np.float32)
            
        if continual_learning_fraction is not None:
            ## last part!
            split_idx = int(len(t_samples)*(1-continual_learning_fraction))
            data_p1, data_p2 = {}, {}
            for k, v in dd.items():
                if k == 'sampler_weights':
                    data_p1[k] = v[:split_idx] if v is not None else None
                    data_p2[k] = v[split_idx:] if v is not None else None
                else:
                    data_p1[k] = v[:split_idx]
                    data_p2[k] = v[split_idx:]

            # 3. Istanzia i due Dataset
            ds_phase1 = MyDataset(
                data=data_p1, t=t_samples[:split_idx], groups=g_samples[:split_idx],
                idx_target=idx_target, idx_target_future=idx_target_future
            )

            ds_phase2 = MyDataset(
                data=data_p2, t=t_samples[split_idx:], groups=g_samples[split_idx:],
                idx_target=idx_target, idx_target_future=idx_target_future
            )
     
            return (ds_phase1, ds_phase2)
        else:
            return MyDataset(dd,t_samples,g_samples,idx_target,idx_target_future)
    
    def _lazy_dataset(self, arrays, labels, gid, pos, sampler_weights_samples, loss_weights, past_steps, future_steps,
                      shift, skip_stacked, keep_entire_seq_while_shifting, idx_target, idx_target_future,
                      continual_learning_fraction):
        """`create_data_loader(lazy=True)`: the LazyDataset (or the two continual learning parts) of the kept samples.

        :meta private:
        """
        gid = np.asarray(gid, dtype=np.int64)
        pos = np.asarray(pos, dtype=np.int64)
        if len(pos)==0:
            beauty_string('WARNING no valid sample in this set','info',True)
        if loss_weights is not None and len(pos)>0:
            ##same check as the stacked version, on the target rows of the kept samples (bad rows counted with a cumsum)
            n_bad = 0
            for g, a in enumerate(arrays):
                lw = a['loss_weights']
                cum = np.concatenate([[0], np.cumsum(~(np.isfinite(lw) & (lw>=0)))])
                p = pos[gid==g] + skip_stacked
                n_bad += int((cum[p+future_steps] - cum[p]).sum())
            assert n_bad==0, f'loss_weights column {loss_weights}: {n_bad} non finite or negative values on the targets of the kept samples'
        if self.sampler_weights is not None:
            sw = np.asarray(sampler_weights_samples, dtype=np.float32)
        else:
            sw = np.ones(len(pos), dtype=np.float32)
        ds = LazyDataset(arrays, labels, gid, pos, past_steps, future_steps, shift, skip_stacked,
                         keep_entire_seq_while_shifting, sw, idx_target, idx_target_future)
        beauty_string(f'Lazy dataset: {len(ds)} samples from {len(arrays)} groups','info',self.verbose)
        if continual_learning_fraction is not None:
            ## last part, as in the stacked version (same sample order: group by group, then time)
            split_idx = int(len(ds)*(1-continual_learning_fraction))
            return (ds.subset(slice(0, split_idx)), ds.subset(slice(split_idx, None)))
        return ds

    def split_for_train(self,
                        perc_train:Union[float,None]=0.6,
                        perc_valid:Union[float,None]=0.2,
                        range_train:Union[List[Union[datetime, str]],None]=None,
                        range_validation:Union[List[Union[datetime, str]],None]=None,
                        range_test:Union[List[Union[datetime, str]],None]=None,
                        past_steps:int = 100,
                        future_steps:int=20,
                        shift:int = 0,
                        keep_entire_seq_while_shifting:bool=False,
                        starting_point:Union[None, dict]=None,
                        skip_step:int=1,
                        normalize_per_group: bool=False,
                        check_consecutive: bool=True,
                        scaler: str='StandardScaler()',
                        continual_learning_fraction:Union[None, float]=None,
                        lazy:bool=False,
                        )->List[DataLoader| None]:
        """Split the data and create the datasets.

        Args:
            perc_train (Union[float,None], optional): fraction of the training set. Defaults to 0.6.
            perc_valid (Union[float,None], optional): fraction of the test set. Defaults to 0.2.
            range_train (Union[List[Union[datetime, str]],None], optional): a list of two elements indicating the starting point and end point of the training set (string date style or datetime). Defaults to None.
            range_validation (Union[List[Union[datetime, str]],None], optional):a list of two elements indicating the starting point and end point of the validation set (string date style or datetime). Defaults to None.
            range_test (Union[List[Union[datetime, str]],None], optional): a list of two elements indicating the starting point and end point of the test set (string date style or datetime). Defaults to None.
            past_steps (int, optional): past step to consider for making the prediction. Defaults to 100.
            future_steps (int, optional): future step to predict. Defaults to 20.
            shift (int, optional): see `create_data_loader`. Defaults to 0.
            keep_entire_seq_while_shifting (bool, optional): if the dataset is shifted, you may want the future data be of length future_step+shift (like informer), default false

            starting_point (Union[None, dict], optional):  see `create_data_loader`. Defaults to None.
            skip_step (int, optional):  see `create_data_loader`. Defaults to 1.
            normalize_per_group (boolean, optional): if true and self.group is not None, the variables are scaled respect to the groups. Default False
            check_consecutive (boolean, optional): if false it skips the check on the consecutive ranges. Default True
            scaler: instance of a sklearn.preprocessing scaler. Default 'StandardScaler()'
            lazy (bool, optional): windows cut on the fly instead of copied (see `create_data_loader`). Default False
        Returns:
            List[DataLoader,DataLoader,DataLoadtrainer]: three dataloader used for training or inference
        """

        beauty_string('Splitting for train','block',self.verbose)

        try:
            ls = self.dataset.shape[0] # length of dataset [number of rows]
        except Exception as _:
            beauty_string('Empty dataset','info', True)
            return [None, None, None]
        
        if range_train is None:
            if self.group is None:
                beauty_string(f'Split temporally using perc_train: {perc_train} and perc_valid:{perc_valid}','section',self.verbose)
                train = self.dataset.iloc[0:int(perc_train*ls)]
                validation = self.dataset.iloc[int(perc_train*ls):int(perc_train*ls+perc_valid*ls)]
                test = self.dataset.iloc[int(perc_train*ls+perc_valid*ls):]
            else:
                beauty_string(f'Split temporally using perc_train: {perc_train} and perc_valid:{perc_valid} for each group!','info',self.verbose)
                train = []
                validation =[]
                test = []
                ls = self.dataset.groupby(self.group).time.count().reset_index()
                for group in self.dataset[self.group].unique():
                    tmp = self.dataset[self.dataset[self.group]==group]
                    lt = ls[ls[self.group]==group].time.values[0]
                    train.append(tmp[0:int(perc_train*lt)])
                    validation.append(tmp[int(perc_train*lt):int(perc_train*lt+perc_valid*lt)])
                    test.append(tmp[int(perc_train*lt+perc_valid*lt):])

                train = pd.concat(train,ignore_index=True)
                validation = pd.concat(validation,ignore_index=True)
                test = pd.concat(test,ignore_index=True)


        else:
            if check_consecutive:
                assert range_train[0]<range_train[1]<=range_validation[0]<range_validation[1]<=range_test[0]<range_test[1], beauty_string(f'The range are not correct','info',True)
            beauty_string('Split temporally using the time intervals provided','section',self.verbose)
            train = self.dataset[self.dataset.time.between(range_train[0],range_train[1])]
            validation =  self.dataset[self.dataset.time.between(range_validation[0],range_validation[1])]
            test =  self.dataset[self.dataset.time.between(range_test[0],range_test[1])]


        beauty_string('Train categorical and numerical scalers','block',self.verbose)

        if self.is_trained:
            pass
        else:
            self.scaler_cat = {}
            self.scaler_num = {}
            if self.group is None or normalize_per_group is False:
                self.normalize_per_group = False
                for c in self.num_var:
                    self.scaler_num[c] =  eval(scaler)
                    self.scaler_num[c].fit(train[c].to_numpy().reshape(-1,1))
                for c in self.cat_var:                               
                    self.scaler_cat[c] =  OrdinalEncoder(dtype=np.int32,handle_unknown= 'use_encoded_value',unknown_value=train[c].nunique())
                    self.scaler_cat[c].fit(train[c].to_numpy().reshape(-1,1))  
            else:
                self.normalize_per_group = True
                self.scaler_cat[self.group] =  OrdinalEncoder(dtype=np.int32,handle_unknown= 'use_encoded_value',unknown_value=train[self.group].nunique())
                self.scaler_cat[self.group].fit(train[self.group].to_numpy().reshape(-1,1))  
                for group in train[self.group].unique():
                    tmp = train[train[self.group]==group]

                    for c in self.num_var:
                        self.scaler_num[f'{c}_{group}'] =  eval(scaler)
                        self.scaler_num[f'{c}_{group}'].fit(tmp[c].to_numpy().reshape(-1,1))
                    for c in self.cat_var:
                        if c!=self.group:                               
                            self.scaler_cat[f'{c}_{group}'] =  OrdinalEncoder(dtype=np.int32,handle_unknown= 'use_encoded_value',unknown_value=train[c].nunique())
                            self.scaler_cat[f'{c}_{group}'].fit(tmp[c].to_numpy().reshape(-1,1))  
 
        dl_train = self.create_data_loader(train,past_steps,future_steps,shift,keep_entire_seq_while_shifting,starting_point,skip_step,continual_learning_fraction=continual_learning_fraction,lazy=lazy)
        dl_validation = self.create_data_loader(validation,past_steps,future_steps,shift,keep_entire_seq_while_shifting,starting_point,skip_step,lazy=lazy)
        if test.shape[0]>0:
            dl_test = self.create_data_loader(test,past_steps,future_steps,shift,keep_entire_seq_while_shifting,starting_point,skip_step,lazy=lazy)
        else:
            dl_test = None
        return dl_train,dl_validation,dl_test
            
    def set_model(self,model:Base,config:dict=None,custom_init:bool=False):
        """Set the model to train

        Args:
            model (Base): see `models`
            config (dict, optional): usually the configuration used by the model. Defaults to None.
            custom_init (bool, optional): if true a custom initialization paradigm will be used (see weight_init in models/utils.py ) .
        """
        self.model = model
        if custom_init:
            self.model.apply(weight_init)
        #self.model.apply(weight_init_zeros)

        self.config = config

        beauty_string('Setting the model','block',self.verbose)
        beauty_string(model,'',self.verbose)
        
    def train_model(self,dirpath:str,
                    split_params:dict,
                    batch_size:int=100,
                    num_workers:int=4,
                    max_epochs:int=500,
                    patience: int =  100,
                    auto_lr_find:bool=True,
                    gradient_clip_val:Union[float,None]=None,
                    gradient_clip_algorithm:str="value",
                    devices:Union[str,List[int]]='auto',
                    precision:Union[str,int]=32,
                    modifier:Union[None,str]=None,
                    modifier_params:Union[None,dict]=None,
                    seed:int=42,
                    skip_compile:bool=True,
                    continual:Union[None,dict]=None,
                    weight_ema:Union[None,float]=None,
                    )-> float:
        """Train the model

        Args:
            dirpath (str): path where to put all the useful things
            split_params (dict): see `split_for_train`
            batch_size (int, optional): batch size. Defaults to 100.
            num_workers (int, optional): num_workers for the dataloader. Defaults to 4.
            max_epochs (int, optional): maximum epochs to perform. Defaults to 500.
            auto_lr_find (bool, optional): find initial learning rate, see  `pytorch-lightening`. Defaults to True.
            gradient_clip_val (Union[float,None], optional): gradient_clip_val. Defaults to None. See https://lightning.ai/docs/pytorch/stable/advanced/training_tricks.html
            gradient_clip_algorithm (str, optional): gradient_clip_algorithm. Defaults to 'norm '. See https://lightning.ai/docs/pytorch/stable/advanced/training_tricks.html
            devices (Union[str,List[int]], optional): devices to use. Use auto if cpu or the list of gpu to use otherwise. Defaults to 'auto'.
            precision  (Union[str,int], optional): precision to use. Usually 32 bit is fine but for larger model you should try 'bf16'. If 'auto' it will use bf16 for GPU and 32 for cpu
            modifier (Union[str,int], optional): if not None a modifier is applyed to the dataloader. Sometimes lightening has very restrictive rules on the dataloader, or we want to use a ML model before or after the DL model (See readme for more information)
            modifier_params (Union[dict,int], optional): parameters of the modifier
            seed (int, optional): seed for reproducibility
            continual (None or dict): if dict it should contains:
                #  continual_learning_fraction: 0.5 ## last half used for continual learning
                #  batch_size: 8 ##smaller
                #  max_epochs: 10 ## if streaming online learning otherwise  betwween 5 and 20
                #  lr: 0.00001 #smaller?
                
            weight_ema (None or float): if given (e.g. 0.999), keep an exponential moving average of the model
                weights (decay per optimizer step, Lightning WeightAveraging): validation, checkpoint selection and the
                saved best model use the AVERAGED weights. Needs lightning>=2.5; ignored with the old pytorch-lightning.
            IF you do so you also need to tell to the model to use the reservoir adding a the dict
            #continual_learning: 
            #   alpha: 0.5
            #  beta: 0.5
            #  capacity: 1000
            #this is WIP will be armonized in future
        """
        beauty_string('Training the model','block',self.verbose)
        if getattr(self, 'loss_weights', None) is not None:
            ##fail before building the data: models with their own loss would silently ignore the weights
            self.model.check_loss_weights_supported('loss_weights')
        self.split_params = split_params
        self.check_custom = False
        
        if continual is None:
            train,validation,test = self.split_for_train(**self.split_params)
            len_train = len(train)
        else:
            train,validation,test = self.split_for_train(**self.split_params,continual_learning_fraction = continual['continual_learning_fraction'])
            len_train = len(train[0])

        accelerator = 'gpu' if torch.cuda.is_available() else "cpu"
        strategy = "auto"
        if accelerator == 'gpu':
            strategy = "auto" ##TODO in future investigate on this
            if precision=='auto':
                precision = 'bf16'
            #"bf16" ##in futuro magari inserirlo nei config, potrebbe essere che per alcuni modelli possa non andare bfloat32
            torch.set_float32_matmul_precision('medium')
            beauty_string('Setting multiplication precision to medium','info',self.verbose)
        else:
            devices = 'auto'
            if precision=='auto':
                precision  = 32
        beauty_string(f'train:{len_train}, validation:{len(validation)}, test:{len(test) if test is not None else 0}','section',self.verbose)
        if (accelerator=='gpu') and (num_workers>0):
            persistent_workers = True
        else:
            persistent_workers = False
            
            
        if modifier is not None:
            assert not self.split_params.get('lazy', False), 'the modifiers need the stacked windows: use split_params lazy=False'
            modifier = eval(modifier)
            modifier = modifier(**modifier_params)
            train, validation = modifier.fit_transform(train=train,val=validation)
            self.modifier = modifier
        else:
            self.modifier = None
        
        if continual is not None:
            beauty_string(f'SPLITTING THE TRAIN IN two: first part normal train, second part continual','section',self.verbose)
            train_dl = DataLoader(train[0], batch_size = batch_size , shuffle=True,drop_last=True,num_workers=num_workers,persistent_workers=persistent_workers)
            train_phase2 = DataLoader(train[1], batch_size = continual['batch_size'] , shuffle=False,drop_last=True,num_workers=num_workers,persistent_workers=persistent_workers)
    
            
        else:
            if self.sampler_weights is not None:
                beauty_string(f'USING SAMPLER IN TRAIN {min(train.sampler_weights)}-{max(train.sampler_weights)}','section',self.verbose)

                sampler = WeightedRandomSampler(train.sampler_weights, num_samples= len(train))
                train_dl = DataLoader(train, batch_size = batch_size , shuffle=False,sampler=sampler,drop_last=True,num_workers=num_workers,persistent_workers=persistent_workers)

            else:
                train_dl = DataLoader(train, batch_size = batch_size , shuffle=True,drop_last=True,num_workers=num_workers,persistent_workers=persistent_workers)
        valid_dl = DataLoader(validation, batch_size = batch_size , shuffle=False,drop_last=False,num_workers=num_workers,persistent_workers=persistent_workers)
        
        if continual is not None:
            beauty_string(f'train:{len(train_dl)},phase2:{len(train_phase2)} validation:{len(valid_dl)}','section',self.verbose)

        else:
            beauty_string(f'train:{len(train_dl)}, validation:{len(valid_dl)}','section',self.verbose)

        if debug_prediction:
            dl = DataLoader(test, batch_size = batch_size , shuffle=False,drop_last=True,num_workers=num_workers,persistent_workers=persistent_workers)
            res = []
            real = []
            for batch in dl:
        

                res.append(self.model.inference(batch).cpu().detach().numpy())
                real.append(batch['y'].cpu().detach().numpy())

            res = np.vstack(res)
            real = np.vstack(real)
            with open('/home/agobbi/Projects/ExpTS/tmp_beginning.pkl','wb') as f:
                import pickle
                pickle.dump([res,real],f)
        
        ##base_v2 models select on a metric shared by every loss_type (Base.selection_loss),
        ##legacy base.py models do not define it and keep val_loss
        monitor = getattr(self.model,'selection_metric','val_loss')
        checkpoint_callback = ModelCheckpoint(dirpath=dirpath,
                                     monitor=monitor,
                                      save_last = True,
                                      every_n_epochs =1,
                                      verbose = self.verbose,
                                      save_top_k = 1,
                                     filename='checkpoint')
        
        es = EarlyStopping(monitor=monitor,patience=patience)
        ema_callbacks = []
        if weight_ema is not None:
            if OLD_PL or not hasattr(pl.callbacks,'WeightAveraging'):
                beauty_string('weight_ema needs lightning>=2.5 (WeightAveraging): ignored','info',True)
            else:
                from torch.optim.swa_utils import get_ema_avg_fn
                ##use_buffers=False: only the parameters are averaged (integer buffers such as step counters are kept)
                ema_callbacks.append(pl.callbacks.WeightAveraging(avg_fn=get_ema_avg_fn(float(weight_ema)), use_buffers=False))
                beauty_string(f'EMA of the weights, decay {weight_ema} per step: validation and checkpoints use the average','info',self.verbose)
        
        #logger = CSVLogger("logs", name=dirpath)
        beauty_string('Init aim','section',self.verbose)


        #https://stackoverflow.com/questions/49201236/check-the-total-number-of-parameters-in-a-pytorch-model
        n_params = sum(dict((p.data_ptr(), p.numel()) for p in self.model.parameters()).values())

        #https://discuss.pytorch.org/t/finding-model-size/130275
        param_size = 0
        for param in self.model.parameters():
            param_size += param.nelement() * param.element_size()
        buffer_size = 0
        for buffer in self.model.buffers():
            buffer_size += buffer.nelement() * buffer.element_size()

        size_all_mb = (param_size + buffer_size) / 1024**2
        tmp = self.config.copy()
        tmp['model_name'] = self.model.name

        #aim_logger.experiment.track(self.model.name,name='model_name')
        if disable_aim is False:
            aim_logger = AimLogger(
                experiment=self.name,
                train_metric_prefix='train_',
                val_metric_prefix='val_',
            )
            aim_logger.experiment.track(n_params,name='N-parameters')
            aim_logger.experiment.track(size_all_mb,name='dim-model-MB')
            aim_logger.experiment.track(len(train_dl.dataset),name='len-train')
            aim_logger.experiment.track(len(valid_dl.dataset),name='len-valid')
            #aim_logger.experiment.track(self.config,name=None)
            
            aim_logger._run['hyperparameters'] = tmp
        else:
            aim_logger = False
        mc = MetricsCallback(dirpath)
        ## TODO se ci sono 2 o piu gpu MetricsCallback non funziona (secondo me fa una istanza per ogni dataparallel che lancia e poi non riesce a recuperare info)
        pl.seed_everything(seed, workers=True)
        self.model.max_epochs = max_epochs
        
        if os.path.isfile(os.path.join(dirpath,'last.ckpt')):
            weight_exists = True
            beauty_string('I loaded a previous checkpoint','section',self.verbose)

        else: 
            weight_exists = False
            beauty_string('I can not load a previous model','section',self.verbose)

        self.model.to(torch.device("cuda:0" if torch.cuda.is_available() else "cpu"))
        if self.model.can_be_compiled() and (skip_compile is False):
            try:
                self.model = torch.compile(self.model)
                beauty_string('Model COMPILED','block',self.verbose)

            except:
                beauty_string('Can not compile the model','block',self.verbose)
        else:
            beauty_string('Model can not still be compiled, be patient','block',self.verbose)

        
        if OLD_PL:
            trainer = pl.Trainer(default_root_dir=dirpath,
                                logger = aim_logger,
                                max_epochs=max_epochs,
                                callbacks=[checkpoint_callback,mc,es],
                                auto_lr_find=auto_lr_find, 
                                accelerator=accelerator,
                                log_every_n_steps=1,
                                devices=devices,
                                strategy=strategy,
                                enable_progress_bar=False,
                                precision=precision,
                                gradient_clip_val=gradient_clip_val,
                                gradient_clip_algorithm=gradient_clip_algorithm)#,devices=1)
        else:
            trainer = pl.Trainer(default_root_dir=dirpath,
                                logger = aim_logger,
                                max_epochs=max_epochs,
                                callbacks=[checkpoint_callback,mc,es]+ema_callbacks,
                                strategy='auto',
                                devices=devices,
                                log_every_n_steps=5,
                                enable_progress_bar=False,
                                precision=precision,
                                gradient_clip_val=gradient_clip_val,
                                gradient_clip_algorithm=gradient_clip_algorithm)#,devices=1)
        tot_seconds = time.time()

        beauty_string(f'tuning lr','section',self.verbose)


        if auto_lr_find and (weight_exists is False):
            try:
                if OLD_PL:
                    lr_tuner = trainer.tune(self.model,train_dataloaders=train_dl,val_dataloaders = valid_dl)
                    files = os.listdir(dirpath)
                    for f in files:
                        if '.lr_find' in f:
                            os.remove(os.path.join(dirpath,f))
                    self.model.optim_config['lr'] = lr_tuner['lr_find'].suggestion()
                else:
                    from lightning.pytorch.tuner import Tuner
                    tuner = Tuner(trainer)
                    lr_finder = tuner.lr_find(self.model,train_dataloaders=train_dl,val_dataloaders = valid_dl)
 
                    self.model.optim_config['lr'] = lr_finder.suggestion() ## we are using it as optim key
            except Exception as e:
                beauty_string(f'There is a problem with the finding LR routine {e}','section',self.verbose)
        beauty_string(f'Start fitting','section',self.verbose)

        if OLD_PL:
            if weight_exists:
                trainer.fit(self.model, train_dl,valid_dl,ckpt_path=os.path.join(dirpath,'last.ckpt'))
            else:
                trainer.fit(self.model, train_dl,valid_dl)
        else:
            if weight_exists:
                trainer.fit(self.model, train_dataloaders = train_dl,val_dataloaders = valid_dl,ckpt_path=os.path.join(dirpath,'last.ckpt'))
            else:
                trainer.fit(self.model, train_dataloaders = train_dl,val_dataloaders = valid_dl)

        


        self.checkpoint_file_best = checkpoint_callback.best_model_path
        self.checkpoint_file_last = checkpoint_callback.last_model_path 
        if self.checkpoint_file_last=='':
            beauty_string('There is a bug on saving last model I will try to fix it','info',self.verbose)
            self.checkpoint_file_last = os.path.join(dirpath, "last.ckpt")
            trainer.save_checkpoint(os.path.join(dirpath, "last.ckpt"))
        if self.checkpoint_file_best=='':
            beauty_string('There is a bug on saving best model I will try to fix it','info',self.verbose)
            self.checkpoint_file_best = os.path.join(dirpath, "checkpoint.ckpt")
            trainer.save_checkpoint(os.path.join(dirpath, "checkpoint.ckpt"))


        self.losses = mc.metrics


        if debug_prediction:
            res = []
            real = []
            for batch in dl:
                res.append(self.model.inference(batch).cpu().detach().numpy())
                real.append(batch['y'].cpu().detach().numpy())

            res = np.vstack(res)
            real = np.vstack(real)
            with open('/home/agobbi/Projects/ExpTS/tmp_after_training.pkl','wb') as f:
                import pickle
                pickle.dump([res,real],f)




        if isinstance(self.losses,dict):
            self.losses = pd.DataFrame(self.losses)
    
        files = os.listdir(dirpath)
        for f in files:
            if '__losses__.csv' in f:
                if isinstance(self.losses,pd.DataFrame):
                    pass
                else:
                    self.losses = pd.read_csv(os.path.join(os.path.join(dirpath,f)))
                os.remove(os.path.join(os.path.join(dirpath,f)))

        self.losses['step'] = 'standard'


        if continual is not None:
            if self.config['model_configs']['continual_learning'] is None:
                raise ValueError("IF YOU ENABLE CONTINUAL LEARNING IN THE TRAINING YOU NEED TO FILL THE continual_learning attribute in model_configs TOO ")

            beauty_string(f'Now I go into continual learning mode','section',self.verbose)          

            base_model_cls = (self.model._orig_mod if isinstance(self.model, torch._dynamo.eval_frame.OptimizedModule) else self.model).__class__
            self.model = base_model_cls.load_from_checkpoint(self.checkpoint_file_best)

            self.model.is_continual_phase = True
            self.model.count_epoch = 0         
            self.model.initialize = False
            
            max_epochs = continual['max_epochs']
            self.model.optim_config['lr']  = continual['lr']
            monitor = getattr(self.model,'selection_metric','val_loss')
            checkpoint_callback_p2 = ModelCheckpoint(dirpath=dirpath,
                                        monitor=monitor,
                                        save_last = True,
                                        every_n_epochs =1,
                                        verbose = self.verbose,
                                        save_top_k = 1,
                                        filename='checkpoint_continual')
            
            es2 = EarlyStopping(monitor=monitor,patience=patience)
            mc2 = MetricsCallback(dirpath)
            trainer_p2 = pl.Trainer(default_root_dir=dirpath,
                                logger = aim_logger,
                                max_epochs=max_epochs,
                                callbacks=[checkpoint_callback_p2,mc2,es2],
                                strategy='auto',
                                devices=devices,
                                log_every_n_steps=5,
                                enable_progress_bar=False,
                                precision=precision,
                                gradient_clip_val=gradient_clip_val,
                                gradient_clip_algorithm=gradient_clip_algorithm)#,devices=1)
            trainer_p2.fit(self.model, train_dataloaders = train_phase2,val_dataloaders = valid_dl)


            self.checkpoint_file_best = checkpoint_callback_p2.best_model_path
            self.checkpoint_file_last = checkpoint_callback_p2.last_model_path 

            if self.checkpoint_file_last=='':
                beauty_string('There is a bug on saving last model I will try to fix it','info',self.verbose)
                self.checkpoint_file_last = os.path.join(dirpath, "last_continual.ckpt")
                trainer_p2.save_checkpoint(os.path.join(dirpath, "last_continual.ckpt"))
            if self.checkpoint_file_best=='':
                beauty_string('There is a bug on saving best model I will try to fix it','info',self.verbose)
                self.checkpoint_file_best = os.path.join(dirpath, "checkpoint_continual.ckpt")
                trainer_p2.save_checkpoint(os.path.join(dirpath, "checkpoint_continual.ckpt"))



            
            
            loss_prev_step = self.losses
            losses = None
            if isinstance(mc2.metrics, dict):
                losses = pd.DataFrame(mc2.metrics)
                losses['step'] = 'continual'
                self.losses = pd.concat([loss_prev_step,losses])


            files = os.listdir(dirpath)
            for f in files:
                if '__losses__.csv' in f:
                    if losses is None:
                        losses = pd.read_csv(os.path.join(os.path.join(dirpath,f)))
                        losses['step'] = 'continual'
                        self.losses = pd.concat(loss_prev_step,losses)
          
                    os.remove(os.path.join(os.path.join(dirpath,f)))



        try:
            if OLD_PL:
                if isinstance(self.model, torch._dynamo.eval_frame.OptimizedModule):
                    self.model = self.model._orig_mod 
                    self.model.load_from_checkpoint(self.checkpoint_file_last)
                else:
                    self.model = self.model.load_from_checkpoint(self.checkpoint_file_last)
            else:
                if isinstance(self.model, torch._dynamo.eval_frame.OptimizedModule):
                    mm = self.model._orig_mod 
                    try:
                        self.model = mm.__class__.load_from_checkpoint(self.checkpoint_file_last,weights_only=False)
                    except:
                        self.model = mm.__class__.load_from_checkpoint(self.checkpoint_file_last)

                else:
                    try:
                        self.model = self.model.__class__.load_from_checkpoint(self.checkpoint_file_last,weights_only=False)
                    except:
                        self.model = self.model.__class__.load_from_checkpoint(self.checkpoint_file_last)

            if debug_prediction:
                res = []
                real = []
                for batch in dl:
            
                    res.append(self.model.inference(batch).cpu().detach().numpy())
                    real.append(batch['y'].cpu().detach().numpy())

                res = np.vstack(res)
                real = np.vstack(real)
                with open('/home/agobbi/Projects/ExpTS/tmp_after_loading.pkl','wb') as f:
                    import pickle
                    pickle.dump([res,real],f)
            
        except Exception as _:
            beauty_string(f'There is a problem loading the weights on file MAYBE CHANGED HOW WEIGHTS ARE LOADED {self.checkpoint_file_last}','section',self.verbose)

        try:
            val_loss = self.losses.val_loss.values[-1]
        except Exception as _:
            beauty_string('Can not extract the validation loss, maybe it is a persistent model','info',self.verbose)
            val_loss = 100
        self.is_trained = True
        
        beauty_string('END of the training process','block',self.verbose)


        if disable_aim is False:
            aim_logger.experiment.track((time.time()-tot_seconds),name='seconds-training')
            aim_logger.experiment.track(val_loss,name='val-loss-end-train')

        
        
        return val_loss 
    
    def inference_on_set(self,batch_size:int=100,
                         num_workers:int=4,
                         split_params:Union[None,dict]=None,set:str='test',
                         rescaling:bool=True,
                         data:Union[None,torch.utils.data.Dataset]=None,
                         continual:Union[None,dict]=None)->pd.DataFrame:
        """This function allows to get the prediction on a particular set (train, test or validation). 

        Args:
            batch_size (int, optional): barch sise. Defaults to 100.
            num_workers (int, optional): num workers. Defaults to 4.
            split_params (Union[None,dict], optional): if not None  the spliting procedure will use the given data otherwise it will use the same configuration used in train. Defaults to None.
            set (str, optional): trai, validation or test. Defaults to 'test'.
            rescaling (bool, optional):  If rescaling is true the output will be rescaled to the initial values. . Defaults to True.
            data (None or pd.DataFrame, optional). If not None the inference is performed on the given data. In the case of custom data please call inference because it will normalize the data for you!
            continual (None or dict): if the model has been trained with the continual learning protocol, we can reuse the reservoir and do some backpropagation step in inference too. This will not replace the checkpoint and save the new reservoir (todo). For now the parameters are lr and update_every_n_batches
        Returns:
            pd.DataFrame: the predicted values in a pandas format
        """
        
        beauty_string('Inference on a set (train, validation o test)','block',self.verbose)
     
        if data is None:
            if split_params is None:
                beauty_string(f'splitting using train parameters {self.split_params}','section',self.verbose)
                train,validation,test = self.split_for_train(**self.split_params)
            else:
                train,validation,test = self.split_for_train(**split_params)

        if set=='test':
            if self.modifier is not None:
                test = self.modifier.transform(test)
            dl = DataLoader(test, batch_size = batch_size , shuffle=False,drop_last=False,num_workers=num_workers)
        elif set=='validation':
            if self.modifier is not None:
                validation = self.modifier.transform(validation)
            dl = DataLoader(validation, batch_size = batch_size , shuffle=False,drop_last=False,num_workers=num_workers)
        elif set=='train':
            if self.modifier is not None:
                train = self.modifier.transform(train)
            dl = DataLoader(train, batch_size = batch_size , shuffle=False,drop_last=False,num_workers=num_workers)    
        elif set=='custom':
            if self.check_custom:
                pass
            else:
                beauty_string('If you are here something went wrong, please report it','section',self.verbose)
            if self.modifier is not None:
                data = self.modifier.transform(data)
            dl = DataLoader(data, batch_size = batch_size , shuffle=False,drop_last=False,num_workers=num_workers)    
  
        else:
            beauty_string('Select one of train, test, or validation set','section',self.verbose)
        self.model.eval()
        
        res = []
        real = []
        self.model.to(torch.device("cuda:0" if torch.cuda.is_available() else "cpu"))
        beauty_string(f'Device used: {self.model.device}','info',self.verbose)

        if continual is not None and self.model.buffer is not None:
            beauty_string('UPDATING THE NETWORK DURING INFERENCE','section',self.verbose)

            self.model.is_continual_phase = True
            device = self.model.device
            self.model.optim_config['lr']  = continual['lr']
            opt_config = self.model.configure_optimizers()
            if isinstance(opt_config, dict):
                optimizer = opt_config["optimizer"]
            elif isinstance(opt_config, (list, tuple)):
                optimizer = opt_config[0]
            else:
                optimizer = opt_config
            update_every_n_batches =  continual['update_every_n_batches']

            for step, batch in enumerate(dl):
                # Move batch tensors to the model's device
                batch = {
                    k: v.to(device) if isinstance(v, torch.Tensor) else v 
                    for k, v in batch.items()
                }


                self.model.eval()
                with torch.no_grad():
                    preds = self.model.inference(batch)
                    res.append(preds.cpu().numpy())
                    real.append(batch['y'].cpu().numpy())
                
                if (step + 1) % update_every_n_batches == 0:
                    self.model.train()
                    if getattr(self.model, 'has_sam_optim', False):
                        def closure():
                            optimizer.zero_grad()
                            loss, _ = self.model._compute_step_loss(batch)
                            loss.backward()
                            return loss

                        optimizer.step(closure)
                
                        # Recompute y_hat to store in the buffer
                        with torch.no_grad():
                            _, y_hat = self.model._compute_step_loss(batch)

                    # B. Standard Optimizer Path (Adam, SGD, etc.)
                    else:
                        optimizer.zero_grad()
                        loss, y_hat = self.model._compute_step_loss(batch)
                        loss.backward()
                        
                        # Gradient clipping if needed
                        if getattr(self, 'gradient_clip_val', None):
                            torch.nn.utils.clip_grad_norm_(
                                self.model.parameters(), 
                                self.gradient_clip_val
                            )
                            
                        optimizer.step()

                    # ==========================================
                    # STEP 3: UPDATE RESERVOIR BUFFER
                    # ==========================================
                    if self.model.save_buffer and self.model.buffer is not None:
                        # Add current batch and its prediction to the replay buffer
                        self.model.buffer.add(batch, y_hat.detach())
                
        else:
            for batch in dl:
                with torch.no_grad():
                    res.append(self.model.inference(batch).cpu().numpy())
                    real.append(batch['y'].cpu().numpy())

        res = np.vstack(res)
        real = np.vstack(real)


        time = dl.dataset.t
        groups = dl.dataset.groups
        #import pdb
        #pdb.set_trace()
        if self.modifier is not None:
            res,real = self.modifier.inverse_transform(res,real)

        ## BxLxCx3
        if rescaling:
            beauty_string('Scaling back','info',self.verbose)
            if self.normalize_per_group is False:
                for i, c in enumerate(self.target_variables):
                    real[:,:,i] = self.scaler_num[c].inverse_transform(real[:,:,i].reshape(-1,1)).reshape(-1,real.shape[1])
                    for j in range(res.shape[3]):
                        res[:,:,i,j] = self.scaler_num[c].inverse_transform(res[:,:,i,j].reshape(-1,1)).reshape(-1,res.shape[1])
            else:
                for group in np.unique(groups):
                    idx = np.where(groups==group)[0]
                    for i, c in enumerate(self.target_variables):
                        real[idx,:,i] = self.scaler_num[f'{c}_{group}'].inverse_transform(real[idx,:,i].reshape(-1,1)).reshape(-1,real.shape[1])
                        for j in range(res.shape[3]):
                            res[idx,:,i,j] = self.scaler_num[f'{c}_{group}'].inverse_transform(res[idx,:,i,j].reshape(-1,1)).reshape(-1,res.shape[1])

        if self.model.use_quantiles:
            time = pd.DataFrame(time,columns=[i+1 for i in range(res.shape[1])])
            
            if self.group is not None:
                time[self.group] = groups
                time = time.melt(id_vars=[self.group])
            else:
                time = time.melt()
            time.rename(columns={'value':'time','variable':'lag'},inplace=True)

                
            tot = [time]
            for i, c in enumerate(self.target_variables):
                tot.append(pd.DataFrame(real[:,:,i],columns=[i+1 for i in range(res.shape[1])]).melt().rename(columns={'value':c}).drop(columns=['variable']))
                ##one column per requested level: <target>_q<level> (e.g. y_q0.05, y_q0.5, y_q0.95)
                for j, q in enumerate(self.model.quantiles):
                    tot.append(pd.DataFrame(res[:,:,i,j],columns=[i+1 for i in range(res.shape[1])]).melt().rename(columns={'value':f'{c}_q{q:g}'}).drop(columns=['variable']))

            res = pd.concat(tot,axis=1)
        
            
        ## BxLxCx1
        else:
            time = pd.DataFrame(time,columns=[i+1 for i in range(res.shape[1])])#.melt()

            if self.group is not None:
                time[self.group] = groups

                time = time.melt(id_vars=[self.group])
            else:
                time = time.melt()
            time.rename(columns={'value':'time','variable':'lag'},inplace=True)
                 

            tot = [time]
            for i, c in enumerate(self.target_variables):
                tot.append(pd.DataFrame(real[:,:,i],columns=[i+1 for i in range(res.shape[1])]).melt().rename(columns={'value':c}).drop(columns=['variable']))
                tot.append(pd.DataFrame(res[:,:,i,0],columns=[i+1 for i in range(res.shape[1])]).melt().rename(columns={'value':c+'_pred'}).drop(columns=['variable']))
            res = pd.concat(tot,axis=1)

        res['prediction_time'] = res.apply(lambda x: x.time-self.freq*x.lag, axis=1)
        return res
    
    def inference(self,batch_size:int=100,
                  num_workers:int=4,
                  split_params:Union[None,dict]=None,
                  rescaling:bool=True,
                  data:pd.DataFrame=None,
                  steps_in_future:int=0,
                  check_holes_and_duplicates:bool=True,
                  is_inference:bool=False)->pd.DataFrame:  ##TODO PUSH THIS ON PTF!
        
        """similar to `inference_on_set`
        only change is split_params that must contain this keys but using the default can be sufficient:
        'past_steps','future_steps','shift','keep_entire_seq_while_shifting','starting_point'
        
        skip_step is set to 1 for convenience (generally you want all the predictions)
        You can set split_params to None and use the standard parameters (at your own risck)
   

        Args:
            batch_size (int, optional): see inference_on_set. Defaults to 100.
            num_workers (int, optional): inference_on_set. Defaults to 4.
            split_params (Union[None,dict], optional): inference_on_set. Defaults to None.
            rescaling (bool, optional): inference_on_set. Defaults to True.
            data (pd.DataFrame, optional): startin dataset. Defaults to None.
            steps_in_future (int, optional): if>0 the dataset is extendend in order to make predictions in the future. Defaults to 0.
            check_holes_and_duplicates (bool, optional): if False the routine does not check for holes or for duplicates, set to False for stacked model. Defaults to True.

        Returns:
            pd.DataFrame: predicted values
        """
        beauty_string('Inference on a custom dataset','block',self.verbose)
        self.check_custom = True ##this is a check for the dataset loading
        ## enlarge the dataset in order to have all the rows needed
        if check_holes_and_duplicates:
            if self.group is None:
                ##freq = pd.to_timedelta(np.diff(data.time).min())
                freq = self.freq #TODO port it into PTF
                beauty_string(f'Detected minumum frequency: {freq}','section',self.verbose)
                ## TODO work on this for consistency
                empty = pd.DataFrame({'time':pd.date_range(data.time.min(),data.time.max()+freq*(steps_in_future+self.split_params['past_steps']+self.split_params['future_steps']),freq=freq)})
  
            else:
                ##the frequency of the training data (a short custom dataset may not show the minimum step)
                freq = self.freq
                beauty_string(f'Detected minumum frequency: {freq} supposing constant frequence inside the groups','section',self.verbose)
                _min = data.groupby(self.group).time.min()
                _max = data.groupby(self.group).time.max()
                empty = []
                for c in data[self.group].unique():
                    empty.append(pd.DataFrame({self.group:c,'time':pd.date_range(_min[c],_max[c]+freq*(steps_in_future+self.split_params['past_steps']+self.split_params['future_steps']),freq=freq)}))
                empty = pd.concat(empty,ignore_index=True)
            dataset = empty.merge(data,how='left')
            #TODO port it into PTF
            for c in self.cat_var:
                self.enrich(dataset, c)
        else:
            dataset = data.copy()
        
        
        if split_params is None:
            split_params = {}
            for c in self.split_params.keys():
                if c in ['past_steps','future_steps','shift','keep_entire_seq_while_shifting','starting_point']:
                    split_params[c] = self.split_params[c]
            split_params['skip_step']=1
            data = self.create_data_loader(dataset,**split_params,is_inference=is_inference)
        else:
            data = self.create_data_loader(data,**split_params,is_inference=is_inference)

        res = self.inference_on_set(batch_size=batch_size,num_workers=num_workers,split_params=None,set='custom',rescaling=rescaling,data=data)
        self.check_custom = False
        return res
        
    def save(self, filename:str)->None:
        """save the timeseries object

        Args:
            filename (str): name of the file
        """
        beauty_string('Saving','block',self.verbose)
        with open(f'{filename}.pkl','wb') as f:
            params =  self.__dict__.copy()
            for k in ['model']:
                if k in params.keys():
                    _ = params.pop(k)
            pickle.dump(params,f)

    def load(self,model:Base, filename:str,load_last:bool=True,dirpath:Union[str,None]=None,weight_path:Union[str, None]=None)->None:
        """ Load a saved model

        Args:
            model (Base): class of the model to load (it will be initiated by pytorch-lightening)
            filename (str): filename of the saved model
            load_last (bool, optional): if true the last checkpoint will be loaded otherwise the best (in the validation set). Defaults to True.
            dirpath (Union[str,None], optional): if None we asssume that the model is loaded from the same pc where it has been trained, otherwise we can pass the dirpath where all the stuff has been saved . Defaults to None.
            weight_path (Union[str, None], optional): if None the standard path will be used. Defaults to None.
        """

            
        
        beauty_string('Loading','block',self.verbose)
        self.modifier = None
        self.check_custom = False
        self.is_trained = True
        with open(filename+'.pkl','rb') as f:
            params = pickle.load(f)
            for p in params:
                setattr(self,p, params[p])
                
        if 'verbose' in self.config['model_configs'].keys():
            self.config['model_configs'] = dict(self.config['model_configs'])
            self.config['model_configs'].pop('verbose')
        ##optim/scheduler config may be missing or None (None = no scheduler): dict(None) used to crash here
        optim_config = self.config.get('optim_config')
        scheduler_config = self.config.get('scheduler_config')
        self.model = model(**dict(self.config['model_configs']),
                           optim_config = dict(optim_config) if optim_config is not None else None,
                           scheduler_config = dict(scheduler_config) if scheduler_config is not None else None,
                           verbose=self.verbose )
        
        
        if weight_path is not None:
            tmp_path = weight_path
        else:
            if self.dirpath is not None:
                directory = self.dirpath
            else:
                directory = dirpath
            ## the pickled dirpath is absolute: if the run was moved (other machine / mount point) fall back to the
            ## folder holding model.pkl, where train.py also writes checkpoint.ckpt / last.ckpt
            if directory is None or not os.path.isdir(directory):
                directory = os.path.dirname(os.path.abspath(filename))
                beauty_string(f'Saved dirpath not found, loading checkpoints from {directory}','info',self.verbose)
                self.dirpath = directory

            if load_last:
                
                try:
                    tmp_path = os.path.join(directory,self.checkpoint_file_last.split('/')[-1])
                    beauty_string(f"Loading {tmp_path}",'section',self.verbose)

                except Exception as _:
                    beauty_string('checkpoint_file_last not defined try to load best','section',self.verbose)
                    tmp_path = os.path.join(directory,self.checkpoint_file_best.split('/')[-1])
                    beauty_string(f"Loading {tmp_path}",'section',self.verbose)
            else:
                try:
                    
                    tmp_path = os.path.join(directory,self.checkpoint_file_best.split('/')[-1])
                    beauty_string(f"Loading {tmp_path}",'section',self.verbose)
                except Exception as _:
                    beauty_string('checkpoint_file_best not defined try to load best','section',self.verbose)
                    tmp_path = os.path.join(directory,self.checkpoint_file_last.split('/')[-1])
                    beauty_string(f"Loading {tmp_path}",'section',self.verbose)
        try:
            #with torch.serialization.add_safe_globals([ListConfig]):
            if OLD_PL:
                self.model = self.model.load_from_checkpoint(tmp_path,verbose=self.verbose,)
            else:
                try:
                    self.model = self.model.__class__.load_from_checkpoint(tmp_path,verbose=self.verbose,weights_only=False)
                except:
                    self.model = self.model.__class__.load_from_checkpoint(tmp_path,verbose=self.verbose)

            self.model.to(torch.device("cuda:0" if torch.cuda.is_available() else "cpu"))

        except Exception as e:
            beauty_string(f'There is a problem loading the weights on file {tmp_path} {e}','section',self.verbose)

        beauty_string(f'RESTORED {tmp_path}','section',self.verbose)
