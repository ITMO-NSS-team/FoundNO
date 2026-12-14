import os
import tempfile

from typing import Tuple, List, Union, Literal, Dict, Any, Final, Optional
from types import BuiltinFunctionType

import numpy as np
import dill
import inspect
import warnings

# from abc import ABC, abstractmethod

from functools import singledispatchmethod

from collections.abc import Callable, Iterator, Mapping

from neuralop.layers.padding import DomainPadding
from neuralop.layers.channel_mlp import ChannelMLP

import torch
from tensordict import TensorDict, make_tensordict
import torch.nn as nn
from torch.nn.parameter import Parameter

from muno.layers.skips import SkipLike
from muno.data.benchmarks.multiphysics_loaders import getSkipsChannel
from muno.layers.embeddings import GridEmbeddingND
from muno.models.mamba_fno import PostLiftMambaLifting as PostLiftMambaLiftingV0

import importlib.util
import inspect
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _load_class_from_file(relative_path, class_name):
    module_path = PROJECT_ROOT / relative_path
    module_name = f"_foundno_dynamic_{module_path.stem}_{class_name.lower()}"
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load module from {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return getattr(module, class_name)

def _post_lift_mamba_lifting():
    return _load_class_from_file("muno/models/mamba_fno.py", "PostLiftMambaLifting")
        
        # sig = inspect.signature(combinator)
        # assert 

# Presets indicate, which tensors shall be passed into the corresponding hidden layers:
# x_0 -> L -> x_1 -> 

# TODO: refactor as a class?

# def generateSkips() -> List[Dict[Tuple[str, int, int], torch.nn.Module]]:
#     return {}

# PRESET_SKIPS = {'dno': ('g', -1, StandardSkip),
#                 'film': ('p', -1, FiLM),
#                 'unet': ('x', , )}


class Muno(nn.Module):
    _single_model: bool = False
    _empty: bool = True

    def __init__(self, liftings: List[torch.nn.Module] = None, core: torch.nn.Module = None,
                 projections: List[torch.nn.Module] = None, single_model: torch.nn.Module = None, 
                 rollover_mode: Literal['autoreg', 'rollout'] = 'autoreg',
                 autoreg_training_mode: Literal['full', 'rolling_origin'] = 'rolling_origin') -> None:
        assert single_model is None or (liftings is None and core is None and projections is None), \
            'incorrect setting of the Muno model: either single_model or liftings, core and projections have to be None'

        self._frozen = False
        self._rollover_mode: Final = rollover_mode
        self._training_mode = autoreg_training_mode

        super().__init__()
        if single_model is None and core is not None:
            self._single_model = False
            if liftings is not None:
                assert isinstance(liftings, list), 'adapeters have to be passed as a LIST of torch.nn.Modules.'
                assert all([isinstance(lift, torch.nn.Module) for lift in liftings]), \
                    'adapeters have to be passed as a list of TORCH.NN.MODULES.'

                assert isinstance(projections, list), 'adapeters have to be passed as a LIST of torch.nn.Modules.'
                assert all([isinstance(projection, torch.nn.Module) for projection in projections]), \
                    'adapeters have to be passed as a list of TORCH.NN.MODULES.'
                assert len(projections) == len(liftings), \
                    f'numbers of projections and liftings have to match, got {len(liftings)} liftings and {len(projections)} projs.'

                self._liftings = torch.nn.ModuleList(liftings)
                self._projections = torch.nn.ModuleList(projections)
                self._adapters_set = True

                self._skip_handlers: List[Dict[int, SkipLike]] = []
            else:
                assert projections is None, 'If liftings arg is None, projections arg has to be None as well.'
                self._adapters_set = False
                self._liftings, self._projections = [], []

            assert isinstance(core, torch.nn.Module), 'core have to be passed as a torch.nn.Module.'
            self._core = core

            self._empty = False
        elif core is None and single_model is not None:
            self._single_model = True
            self._liftings, self._projections = [], []            
            self._core = single_model
            self._empty = False
            self._skip_handlers: List[Dict[int, SkipLike]] = [{}]
            self._adapters_set = True
        # for name, param in self.named_parameters():
        #     print(f"Layer: {name} | Size: {param.size()} | Values : {param.data}", end = '\n')
        # tpoc = 0
        # for param in self.parameters():
        #     tpoc += 1
        # print(f'tpoc: {tpoc}')


    # def setSkip(self, skip: torch.nn.Module, mode: str, skip_from: int, skip_to: int):
    #     self._horizontal_skips_map[]
    # TODO: implement correct mapping method

    @property
    def adapters_num(self):
        if self._single_model:
            return 1
        else:
            return len(self._liftings)

    def setAdapter(self, lifting: torch.nn.Module, projection: torch.nn.Module, skip: Dict[int, SkipLike] = None):
        self._liftings.append(lifting)
        self._projections.append(projection)
        
        if skip is not None:
            assert isinstance(skip, dict), \
                'Skip must be passed as a DICT of format int: SkipLike-object.'
            assert all([isinstance(key, int) for key in skip.keys()]), \
                'Skip must be passed as a dict of format INT: SkipLike-object.'
            assert all([isinstance(value, SkipLike) for value in skip.values()]), \
                'Skip must be passed as a dict of format int: SKIPLIKE-object.'
            
            self._skip_handlers.append(skip)

    def setSkips(self, skips: List[Union[List[SkipLike], Dict[Any, SkipLike]]]):
        assert len(skips) == self.adapters_num, \
            'Length of passed skips does not match the number of adapteres'
        if all([isinstance(skip, list) for skip in skips]):
            self._skip_handlers = [{hash(single_skip): single_skip for single_skip in skip} for skip in skips]
        elif all([isinstance(skip, dict) for skip in skips]):
            self._skip_handlers = skips #[list(skip.values()) for skip in skips]
        else:
            raise TypeError("Incorrect type of skips passed into Muno.setSkips!")

    def to(self, device):
        super().to(device=device)
        if not self._single_model:
            for idx in range(self.adapters_num):
                self._liftings[idx].to(device=device)
                self._projections[idx].to(device=device)
                
                if len(self._skip_handlers) != 0 and self._skip_handlers[idx] is not None:
                    for key in self._skip_handlers[idx].keys():
                        self._skip_handlers[idx][key].to(device)

        self._core.to(device=device)

    def parameters(self, recurse = True) -> Iterator[Parameter]:
        for lift in self._liftings:
            yield from lift.parameters(recurse=recurse)

        yield from self._core.parameters(recurse=recurse)

        for proj in self._projections:
            yield from proj.parameters(recurse=recurse)

        for adapter_skips in self._skip_handlers:
            for skip in adapter_skips.values():
                yield from skip.parameters(recurse=recurse)

        yield from ()

    def named_parameters(self, prefix = '', recurse = True, remove_duplicate = True):
        for lift in self._liftings:
            yield from lift.named_parameters(prefix = prefix, recurse = recurse, remove_duplicate = remove_duplicate)

        yield from self._core.named_parameters(prefix = prefix, recurse = recurse, remove_duplicate = remove_duplicate)

        for proj in self._projections:
            yield from proj.named_parameters(prefix = prefix, recurse = recurse, remove_duplicate = remove_duplicate)

        for adapter_skips in self._skip_handlers:
            for skip in adapter_skips.values():
                yield from skip.named_parameters(prefix = prefix, recurse = recurse, remove_duplicate = remove_duplicate)

        yield from ()

    def setMode(self, mode: Literal['pretrain', 'finetune', 'eval'] = 'pretrain') -> None:
        assert mode in {'pretrain', 'finetune', 'eval'}, \
            f"Got incorrect mode {mode}, expected 'pretrain', 'finetune', or 'eval'."
        assert not self._empty, 'Trying to set mode for an empty model.'
        self._mode = mode
        if mode == 'finetune' or mode == 'eval':
            for param in self._core.parameters():
                param.requires_grad = False

        if mode == 'eval':
            for adapter_idx, _ in enumerate(self._liftings):
                for param in self._liftings[adapter_idx].parameters():
                    param.requires_grad = False

                for param in self._projections[adapter_idx].parameters():
                    param.requires_grad = False

    @staticmethod
    def splitChannels(indexes: Any, to_slice: torch.Tensor, axis: int = 1) -> Tuple[torch.Tensor, TensorDict]:
        try:
            cutout_idxs = set(indexes)
        except:
            warnings.warn(f"Got incorrect indexes in splitChannels, defaulting to spliting nothing from the argument")
            return to_slice, TensorDict({})
        
        remaining_idxs = torch.tensor([idx for idx in list(range(to_slice.shape[axis])) 
                                        if idx not in cutout_idxs]).to(torch.int32).to(to_slice.device)

        def prepareSkipTensor(tensor: torch.Tensor, axis: int, key: int):
            tensor_slice = torch.select(tensor, axis, key).unsqueeze(axis)
            assert tensor_slice.shape[1] == 1, \
                f'Tensors must represent single channels of the input, instead got {tensor_slice.shape[1]} chan. at once.'

            if all([len(torch.unique(tensor_slice[traj_idx:traj_idx+1, 0:1, ...])) == 1 for traj_idx in range(tensor_slice.shape[0])]):
                tensor_slice = torch.unique(tensor_slice[:, 0:1, ...]).unsqueeze(axis)

            return tensor_slice

        with torch.no_grad(): # torch.select(to_slice, axis, key).unsqueeze(axis)
            skip_args = make_tensordict({str(key): prepareSkipTensor(to_slice, axis, key) for key in cutout_idxs}, # 
                                        batch_size=[to_slice.shape[0],],
                                        device = to_slice.device)
            to_slice = to_slice.index_select(axis, remaining_idxs)
        
        return to_slice, skip_args

    def freezeParameters(self):
        self.eval()

        for param in self.parameters():
            param.requires_grad = False
        self._frozen = True

    def unfreezeParameters(self):
        self.train()
        
        for param in self.parameters():
            param.requires_grad  = True
        self._frozen = False

    @singledispatchmethod
    def forward(self, x, adapter_idx: int = 0, output_shape = None, **kwargs):
        raise NotImplementedError('Default generic singledispatch method is not available.')

    @forward.register
    def _(self, x: dict, adapter_idx: int = None, output_shape = None, **kwargs) -> Dict[int, torch.Tensor]:
        # Argument x is expected to have forms of Dict[int, torch.Tensor]
        assert len(x) == self.adapters_num, 'Mismatching adapters and problems in forward inputs.'
        if adapter_idx is not None:
            warnings.warn(f"Calling dict-mapped forward desipte having explicitly passed adapter index: {adapter_idx}.")
        # if len(self._skip_handlers) != 0:
        #     self._skip_handlers = [None,] * len(self._liftings) 

        return {adapter_idx: self.forward(inp_tensor, adapter_idx = adapter_idx) for adapter_idx, inp_tensor in x.items()}

    @forward.register
    def _(self, x: torch.Tensor, adapter_idx: int = 0, output_shape = None, **kwargs) -> torch.Tensor:
        if self._rollover_mode == 'rollout':
            return self._forward_simple(x, adapter_idx=adapter_idx, output_shape=output_shape, **kwargs)
        elif self._rollover_mode == 'autoreg':
            autoreg_training_mode = kwargs.get('autoreg_training_mode', self._training_mode)
            return self._forward_autoreg(x, adapter_idx=adapter_idx, output_shape=output_shape, 
                                         autoreg_training_mode = autoreg_training_mode, **kwargs)
        else:
            raise RuntimeError(f'Incorrect modes selected for training: {self._mode} and {self._training_mode}')


    def _forward_simple(self, x: torch.Tensor, adapter_idx: int = 0, output_shape = None, **kwargs):
        # pad = DomainPadding(domain_padding = [0.25,] + [0.]*(x.ndim - 3))
        # x  = pad.pad(x)

        #  skip_handlers: List[Dict[Tuple[int, int, int, str], SkipLike]] = None,
        if len(self._skip_handlers) == 0 or self._skip_handlers is None: # len(self._skip_handlers) != 0 and 
            self._skip_handlers = [{} for _ in self._liftings]

        # print(f'self._skip_handlers[adapter_idx]: {self._skip_handlers[adapter_idx]}')
        if any([-2 == skip.info()[1] for skip in self._skip_handlers[adapter_idx].values()]): # len(self._skip_handlers) != 0 and 
            skips_channels = getSkipsChannel(self._skip_handlers[adapter_idx], lambda x: x.origin == -2)

            x, skip_from_init = self.splitChannels(skips_channels, x, axis = 1)
            skip_tensors = {-2: skip_from_init,}
        else:
            skip_tensors = {}

        if output_shape is not None:
            raise NotImplementedError('Unexpected behavior, output shape has to be None')
        if self._empty or not self._adapters_set:
            raise RuntimeError('Trying to call an unprepared model')

        if not self._single_model:
            if isinstance(self._liftings[adapter_idx], torch.nn.Module):
                x = self._liftings[adapter_idx](x) # add **kwargs processor 
                if any([-1 == skip.info()[1] for skip in self._skip_handlers[adapter_idx].values()]):
                    skip_tensors[-1] = torch.clone(x)    

            elif isinstance(self._liftings[adapter_idx], (list, tuple)):
                assert len(self._liftings[adapter_idx], 2), 'Liftings must be no more, than 2 sequential models.'
                x = self._liftings[adapter_idx][0](x)

                if isinstance(self._liftings[adapter_idx][0], GridEmbeddingND): # Hardcoded DNO block
                    if any([-1 == skip.info()[1] for skip in self._skip_handlers[adapter_idx].values()]):
                        grid = self._liftings[adapter_idx][0].grids[None, :, None, ...]
                        expanding_shape = [-1] * x.ndim
                        expanding_shape[0] = x.shape[0] # to match the batches
                        expanding_shape[2] = x.shape[2]

                        grid = grid.expand(*expanding_shape)
                        skip_tensors[-1] = torch.clone(grid)
                

        # print(f'skip_tensors: {skip_tensors}')
        x = self._core(x, skip_tensors, self._skip_handlers[adapter_idx])

        if not self._single_model:
            x = self._projections[adapter_idx](x) # add **kwargs processor

        # x = pad.unpad(x)
        return x

    def _forward_autoreg(self, x: torch.Tensor, adapter_idx: int = 0, output_shape = None, **kwargs):
        assert 'autoreg_training_mode' in kwargs.keys(), \
             'autoreg_training_mode needs to be explicitly set for _forward_autoreg' # self._training_mode

        # _training_mode =
        t_max = kwargs.get('t_max', x.shape[2])
        t_step = kwargs.get('t_step', 1./x.shape[2])

        if len(self._skip_handlers) != 0 and self._skip_handlers is None:
            self._skip_handlers = [{} for _ in self._liftings]
        if len(self._skip_handlers) != 0 and any([-2 == skip.info()[1] for skip in self._skip_handlers[adapter_idx].values()]):
            skips_channels = getSkipsChannel(self._skip_handlers[adapter_idx], lambda x: x.origin == -2)
        else:
            skips_channels = set()

        modelled_channels = tuple([i for i in range(x.shape[1]) if i not in skips_channels])
        with torch.no_grad():        
            pred = x[:, modelled_channels, 0:1, ...].repeat(*[1, 1, t_max] + [1,]*(x.ndim-3))
        # print(f'In _forward_autoreg: pred shape is {pred.shape}')

        for t_idx in range(1, t_max): # Asserting, that we need to start from idx 0, may be subject to change
            if kwargs["autoreg_training_mode"] == 'rolling_origin':
                # pred[:, :, t_idx:t_idx+1, ...] = x[:, modelled_channels, t_idx-1:t_idx, ...] + \
                #                                  t_step * self._forward_simple(x[:, :, t_idx-1:t_idx, ...],
                #                                                                adapter_idx=adapter_idx,
                #                                                                output_shape=output_shape,
                #                                                                **kwargs)
                pred[:, :, t_idx:t_idx+1, ...] = self._forward_simple(x[:, :, t_idx-1:t_idx, ...],
                                                                      adapter_idx=adapter_idx,
                                                                      output_shape=output_shape,
                                                                      **kwargs)                

            elif kwargs["autoreg_training_mode"] == 'full':
                with torch.no_grad():
                    x_modified = x[:, :, t_idx-1:t_idx, ...]
                    # replacing modelled channels, leaving forcings, and other features
                    x_modified[:, modelled_channels, ...] = pred[:, :, t_idx-1:t_idx, ...] 

                # pred[:, :, t_idx:t_idx+1, ...] = pred[:, :, t_idx-1:t_idx] + t_step * self._forward_simple(x_modified,
                #                                                                                            adapter_idx=adapter_idx,
                #                                                                                            output_shape=output_shape,
                #                                                                                            **kwargs)    

                pred[:, :, t_idx:t_idx+1, ...] = self._forward_simple(x_modified, adapter_idx=adapter_idx, 
                                                                      output_shape=output_shape, **kwargs)                                   
            else:
                raise RuntimeError("kwargs['autoreg_training_mode'] argument is missing from _forward_autoreg")

        return pred

    @classmethod
    def load(cls, model_path: Union[str, Tuple[Union[None, str, Tuple[str]]]], _SAVE_LOAD_PARAMS: dict = {}):
        if isinstance(model_path, str):
            core = torch.load(f = model_path, pickle_module = dill, **_SAVE_LOAD_PARAMS)
            return cls(single_model = core)
        else:
            assert isinstance(model_path, tuple) and len(model_path) == 3, \
                'Saving lifting-main part-projection model requires tuple of str arg with len 3.'
            assert isinstance(model_path[1], str), 'Main core path has to be a str.'
            main_fno = torch.load(f = model_path[1], pickle_module = dill, **_SAVE_LOAD_PARAMS)

            if model_path[0] is None:
                assert (model_path[0] is None), 'Can not load projections without liftings.'
                input_adapters, output_adapters = None, None

            elif isinstance(model_path[0], str):
                assert isinstance(model_path[2], str), 'If lifting is passed as a str, proj. has to be a str too.'
                input_adapters = torch.load(f = model_path[0], pickle_module = dill, **_SAVE_LOAD_PARAMS)
                output_adapters = torch.load(f = model_path[2], pickle_module = dill, **_SAVE_LOAD_PARAMS)

            else:
                assert (isinstance(model_path[0], (list, tuple))), \
                    'Liftings have to be passed as list or tuple, if multiple adapters are expected.'
                assert (len(model_path[0]) == len(model_path[2])), \
                    f'If liftings are passed as {len(model_path[0])} elems, proj. has to be a {len(model_path[2])} elems.'
                input_adapters, output_adapters = [], []
                for adapter_idx in range(len(model_path[0])):
                    input_adapters.append(torch.load(f = model_path[0][adapter_idx], 
                                                     pickle_module = dill, **_SAVE_LOAD_PARAMS))
                    output_adapters.append(
                        torch.load(f = model_path[2][adapter_idx],
                                   pickle_module = dill, **_SAVE_LOAD_PARAMS))

            return cls(liftings = input_adapters, core = main_fno, projections = output_adapters)


    @staticmethod
    def _atomic_save(obj, path: str, save_kwargs: dict) -> None:
        path = os.path.abspath(path)
        directory = os.path.dirname(path) or "."
        os.makedirs(directory, exist_ok=True)

        # mkstemp gives us a unique name and an open fd on the *same* filesystem
        fd, tmp_path = tempfile.mkstemp(
            prefix=os.path.basename(path) + ".",
            suffix=".tmp",
            dir=directory,
        )
        try:
            with os.fdopen(fd, "wb") as f:
                torch.save(obj=obj, f=f, pickle_module=dill, **save_kwargs)
                f.flush()
                os.fsync(f.fileno())          # flush kernel buffers before rename

            os.replace(tmp_path, path)        # <- atomic swap, near-instant

            # Optional: fsync the directory so the rename is durable across power loss.
            try:
                dir_fd = os.open(directory, os.O_RDONLY)
                try:
                    os.fsync(dir_fd)
                finally:
                    os.close(dir_fd)
            except OSError:
                pass

        except BaseException:
            # Covers KeyboardInterrupt, exceptions from torch.save, etc.
            try:
                os.remove(tmp_path)
            except OSError:
                pass
            raise


    def save(self, model_path: Union[str, Tuple[str, List[str]]], _SAVE_LOAD_PARAMS: Optional[dict] = None):
        if _SAVE_LOAD_PARAMS is None:
            _SAVE_LOAD_PARAMS = {}
        
        if self._single_model:
            assert isinstance(model_path, str), 'Saving of a single model requires a single path str argument'
            self._atomic_save(obj=self._core, path=model_path, save_kwargs=_SAVE_LOAD_PARAMS)
        else:
            assert isinstance(model_path, tuple) and len(model_path) == 3, \
                'Saving lifting-main part-projection model requires tuple of str arg with len 3'
            self._atomic_save(obj=self._core, path=model_path[1], save_kwargs=_SAVE_LOAD_PARAMS)

            if isinstance(model_path[0], str):
                assert isinstance(model_path[2], str), \
                    'If a string is a path for lifting model, a string has to be a path for proj. too.'
                warnings.warn("Saving a single lifting and projection.")
                self._atomic_save(obj=self._liftings[0], path=model_path[0], save_kwargs=_SAVE_LOAD_PARAMS)
                self._atomic_save(obj=self._projections[0], path=model_path[2], save_kwargs=_SAVE_LOAD_PARAMS)

            elif isinstance(model_path[0], (list, tuple)):
                assert (isinstance(model_path[2], (list, tuple)) and len(model_path[0]) == len(model_path[2])), \
                    'If a list/tuple is a path for lifting model, a list/tuple has to be a path for proj. too.'
                assert self.adapters_num == len(model_path[2]), 'Mismatching numbers of filenames and submodels.'
                for idx in range(len(model_path[0])):
                    self._atomic_save(obj=self._liftings[idx], path=model_path[0][idx],
                                      save_kwargs=_SAVE_LOAD_PARAMS)
                    self._atomic_save(obj=self._projections[idx], path=model_path[2][idx],
                                      save_kwargs=_SAVE_LOAD_PARAMS)
                    if len(self._skip_handlers) > 0 and self._skip_handlers[idx] is not None:
                        for skip_idx, _ in enumerate(self._skip_handlers[idx].values()):
                            try:
                                skip_path_init: str = model_path[3][idx]
                                skip_path = skip_path_init.removesuffix(".pt")
                                skip_path += f'_{skip_idx}.pt'
                                self._atomic_save(obj=self._skip_handlers[idx][skip_idx], path=skip_path,
                                                  save_kwargs=_SAVE_LOAD_PARAMS)
                            except BaseException as excptn:
                                warnings.warn(f"Failed to save skip {idx}-{skip_idx} due to {excptn.__cause__}")


    def toDataParallel(self, devices: Union[List[int], int] = [], dim: int = 0) -> torch.nn.DataParallel:
        if isinstance(devices, int):
            devices = [devices,]

        self.to(devices[0])
        parallelized = torch.nn.DataParallel(self, device_ids = devices, dim = dim)
        parallelized.to(devices[0])
        return parallelized

def getWeightsToSparsify(model: Muno) -> List[Tuple[torch.Tensor, torch.Tensor]]:
    '''
    Method to get weights to sparsify: last layer of the liftings' and the first of the projections' ChannelMLPs.
    '''
    assert isinstance(model, Muno), f'Expected Muno, got {type(model)}.'
    if model._single_model:
        device = model._core.device()
        return torch.Tensor([], device = device)
    else:
        weights = []
        for lift, proj in zip(model._liftings, model._projections):
            adapter_weights = []
            if isinstance(lift, ChannelMLP):
                adapter_weights.append(lift.fcs[-1].weight) # , proj.fcs[0].weight) 
            elif isinstance(lift, nn.Linear):
                adapter_weights.append(lift.weight) # , proj.fcs[0].weight)
            else:
            # elif isinstance(lift, (PostLiftMambaLiftingV0, _post_lift_mamba_lifting())):
                try:
                    adapter_weights.append(lift.lifting.fcs[-1].weight) # , proj.fcs[0].weight)                
                except:
                    raise TypeError(f"Unknown lifting type: expected ChannelMLP, PostLiftMambaLifting (or {_post_lift_mamba_lifting()}) " +
                                    f"or nn.Linear, got {type(lift)}.")

            if isinstance(proj, ChannelMLP):
                adapter_weights.append(proj.fcs[0].weight) # , proj.fcs[0].weight)
            elif isinstance(proj, nn.Linear):
                adapter_weights.append(proj.weight) # , proj.fcs[0].weight)
            else:
                raise TypeError(f"Unknown projection type: expected ChannelMLP or nn.Linear, got {type(proj)}.")            
            weights.append(tuple(adapter_weights))

        return weights

class CompositeMuno(nn.Module):
    def __init__(self, models: torch.nn.ModuleList, *args, **kwargs):
        CompositeMuno.validateSubmodels(models)
        
        super().__init__()
        self._submodels = models
        self._frozen_idx = 0

    @staticmethod
    def validateSubmodels(models: torch.nn.ModuleList) -> None:
        '''
        Method to validate submodels, passed into CompositeMuno.
        '''
        for model in models:
            assert isinstance(model, (Muno, torch.nn.ModuleList)), \
                f'Invalid submodel type: expected Muno or torch.nn.ModuleList, got {type(model)}.'

        adapters_num = models[0].adapters_num if isinstance(models[0], Muno) else len(models[0])
        for model in models[1:]:
            if isinstance(model, Muno):    
                assert adapters_num == model.adapters_num, \
                    f'All submodels must have the same number of adapters: expecting {adapters_num}, got {model.adapters_num}.'
            else:
                assert adapters_num == len(model), \
                    f'All submodels must have the same number of adapters: expecting {adapters_num}, got {len(model)}.'

    def forward(self, x, adapter_idx: int = 0, max_model_idx: int = None, 
                output_shape = None, *args, **kwargs) -> torch.Tensor:
        if max_model_idx == -1:
            max_model_idx = len(self._submodels)   

        if max_model_idx is None:
            max_model_idx = self._frozen_idx

        for i in range(max_model_idx):
            if isinstance(self._submodels[i], torch.nn.ModuleList):
                x  = self._submodels[i][adapter_idx](x, *args, **kwargs)
            else:
                x = self._submodels[i](x, adapter_idx, output_shape, *args, **kwargs)
        return x

    def toDataParallel(self, devices: Union[List[int], int] = [], dim: int = 0) -> torch.nn.DataParallel:
        if isinstance(devices, int):
            devices = [devices,]

        self.to(devices[0])
        parallelized = torch.nn.DataParallel(self, device_ids = devices, dim = dim)
        parallelized.to(devices[0])
        return parallelized

    def freezeSubmodel(self, idx: int) -> None:
        if idx >= len(self._submodels):
            raise ValueError(f"Cannot freeze submodel {idx} as it is out of range")
        
        self._submodels[idx].eval()
        for param in self._submodels[idx].parameters():
            param.requires_grad = False

    def freezeNextSubmodel(self) -> None:
        self._frozen_idx += 1
        if self._frozen_idx  >= len(self._submodels):
            raise ValueError(f"Cannot freeze submodel {self._frozen_idx} as it is out of range")
        
        self.freezeSubmodel(self._frozen_idx)

    def unfreezeSubmodel(self, idx: int) -> None:
        if idx >= len(self._submodels):
            raise ValueError(f"Cannot unfreeze submodel {idx} as it is out of range")
        
        self._submodels[idx].train()
        for param in self._submodels[idx].parameters():
            param.requires_grad = True

    def unfreezeAllSubmodels(self) -> None:
        for idx in range(self._frozen_idx):
            self.unfreezeSubmodel(idx)

    def save(self, paths: List[Union[str, Tuple[str, List[str]]]], _SAVE_LOAD_PARAMS: List[dict] = None) -> None:
        assert len(paths) == len(self._submodels), \
            f"Number of paths must match number of submodels, instead got {len(paths)} and {len(self._submodels)}"

        if _SAVE_LOAD_PARAMS is None:
            _SAVE_LOAD_PARAMS = [{None}] * len(paths)

        for model, path, params in zip(self._submodels, paths, _SAVE_LOAD_PARAMS):
            if isinstance(model, Muno):
                model.save(path, params)
            else:
                for ad_idx, submodel_adapter in enumerate(model):
                    torch.save(obj=submodel_adapter, pickle_module=dill, f=path[ad_idx],
                               **params)

    @classmethod
    def load(cls, prototype: List[bool], # prototype defines structure: if True - Muno model, if False - ModuleList
             model_path: List[Union[str, Tuple[Union[None, str, Tuple[str]]]]],
             _SAVE_LOAD_PARAMS: List[dict] = None, *args, **kwargs):
        if _SAVE_LOAD_PARAMS is None:
            _SAVE_LOAD_PARAMS = [{None}] * len(model_path)

        submodels = []
        for muno_flag, path, params in zip(prototype, model_path, _SAVE_LOAD_PARAMS):
            if muno_flag:
                model = Muno.load(path, params)
            else:
                model = torch.load(path, pickle_module=dill, **params)
            submodels.append(model)

        return cls(submodels, *args, **kwargs)