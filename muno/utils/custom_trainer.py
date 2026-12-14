import os
import warnings
import logging
import json
import csv
import time
from functools import reduce
from contextlib import nullcontext

from pathlib import Path, PosixPath

import math

from functools import singledispatchmethod
from typing import Tuple, List, Union, Dict, Literal

import numpy as np
import torch
import torch.distributed as dist

import dill

from neuralop.data.transforms.data_processors import DataProcessor

from muno.utils.data_utils import Dataset, Heatmap
from torch.utils.data import DataLoader
from muno.models.muno import Muno, getWeightsToSparsify
from muno.data.benchmarks.datasets import MultiPhysicsDataset

from muno.utils.logger import Logger
from muno.utils.optimizer_utils import set_optimizer, set_scheduler
from muno.utils.training_utils import LpLoss

@torch.no_grad()
def sparsifyMapping(weight: torch.Tensor,
                    thr: float = 0.5,
                    dim: Literal['input', 'output'] = 'output') -> torch.Tensor:
    '''
    Sparsifies the mapping of a convolutional layer or linear operator.

    Parameters
    ----------
    weight : torch.Tensor
        The weight of the convolutional layer.
    thr : float, optional
        The threshold for sparsification, by default 0.5
    dim : Literal['input', 'output'], optional
        The dimension to sparsify, by default 'output' (i.e. 0-th dimension of linear operator)
    '''
    dims = list(range(0, weight.ndim))
    weight_shape = [1] * weight.ndim
    if dim == 'input':
        dims.pop(1)
        weight_shape[1] = -1
    elif dim == 'output':
        dims.pop(0)
        weight_shape[0] = -1
    else:
        raise ValueError('dim must be either "input" or "output"')

    norm = weight.abs().sum(dim = dims)
    scale = torch.clamp(1 - thr / norm.clamp_min(1e-12), min = 0)
    weight.mul_(scale.view(*weight_shape))


def sparsifyMuno(model: Union[Muno, torch.nn.parallel.DistributedDataParallel],
                 thr: float, sparsify: bool = True):
    '''
    Sparsify the model's weights.

    Parameters
    ----------
    model : Muno
        The model to sparsify.
    thr : float
        The sparsity threshold.
    sparsify : bool
        Whether to sparsify the model. If False, the function will do nothing and return None.
    '''
    if not sparsify:
        return None

    if isinstance(model, Muno):    
        weights = getWeightsToSparsify(model)
    elif isinstance(model, torch.nn.parallel.DistributedDataParallel):
        weights = getWeightsToSparsify(model.module)
    else:
        raise TypeError(f'Model must be a Muno instance or a DistributedDataParallel instance, instead got {type(model)}.')
  
    for idx, _ in enumerate(weights):
        sparsifyMapping(weights[idx][0], thr, 'output')
        sparsifyMapping(weights[idx][1], thr, 'input')


class Trainer(object):
    mixed_precision = False  # Load them from param json
    verbose = False
    eval_interval = 1000
    device = None

    _SAVE_LOAD_PARAMS = {}

    def __init__(self, backup_loc: str = None, device = None,
                 enforce_channel_sparsity: bool = True,
                 sparsity_threshold: float = 1e-3):# , devices: List[int] = [0,]):
        self._enforce_channel_sparsity = enforce_channel_sparsity
        self._sparsity_threshold = sparsity_threshold

        try:
            self.local_rank = int(os.environ["LOCAL_RANK"])
        except KeyError:
            self.local_rank = 0

        try:
            self.global_rank = int(os.environ["RANK"])  
        except KeyError:
            self.global_rank = 0

        if backup_loc is None:
            backup_loc = os.path.join(os.getcwd(), 'backup')
        self._backup_loc = backup_loc

        self.model = None
        self._best_val_loss = torch.inf

        self._history_csv_path = None
        self._history_jsonl_path = None
        self._training_start_time = None

        self.gradient_accumulation_steps = 1

        self._sample_vis_path = None

        if device is not None:
            self.to(device)

    def setSampleVisPath(self, path: str, heatmap_save_kwargs: dict = None):
        print(f'Set saving path for visualization: {path}.')
        if heatmap_save_kwargs is None:
            heatmap_save_kwargs = {}

        self._visualize_kwargs = heatmap_save_kwargs
        if not isinstance(path, PosixPath):
            self._sample_vis_path = Path(path)
        else:
            self._sample_vis_path = path

        self._sample_vis_path.mkdir(parents=True, exist_ok=True)

    @singledispatchmethod
    def buildModel(self, model):
        raise NotImplementedError("Cannot declare model with anything, but nn Module or tuple of nn Modules")

    @buildModel.register
    def _(self, model: Muno):
        self._muno_model = True
        self.model = model
        self.params_to_optimize = [{'params': self.model.parameters()}, ]

        if self.device is not None:
            self.to(self.device)

    @buildModel.register
    def _(self, model: torch.nn.parallel.DistributedDataParallel):
        self._muno_model = True
        self.model = model
        self.params_to_optimize = [{'params': self.model.parameters()}, ]

        if self.device is not None:
            self.to(self.device)

    @buildModel.register
    def _(self, model: torch.nn.Module):
        self._muno_model = False
        self.model = model
        self.params_to_optimize = [{'params': self.model.parameters()}, ]

        if self.device is not None:
            self.to(self.device)

    @buildModel.register
    def _(self, model: tuple):  # expect Tuple[List[torch.nn.Module], torch.nn.Module, List[torch.nn.Module]]
        raise NotImplementedError('Depricated method, use Muno model instead.')
        assert len(model) == 3, \
            'Multiple adapter architecture requires sequence of input adapters -> single model -> output adapters'

        assert isinstance(model[0], list) and isinstance(model[0][0], torch.nn.Module), \
            'Liftings have to be set as a list of torch nn Modules'

        assert isinstance(model[1], torch.nn.Module), \
            'Main neural operator model has to be set as a single torch nn Module'

        assert isinstance(model[2], list) and isinstance(model[2][0], torch.nn.Module), \
            'Projections have to be set as a list of torch nn Modules'

        assert len(model[0]) == len(model[2]), 'Numbers of liftings and projections have to match.'

        self._single_model = False
        self.input_adapters = model[0]
        self.main_fno = model[1]
        self.output_adapters = model[2]

        self.params_to_optimize = []

        # all changes in pdebench_multiphysics_pretrain.yaml ###########################################################
        if getattr(self, "train_main_fno", False):
            self.params_to_optimize.append({"params": self.main_fno.parameters()})

        for idx_expert_nn, _ in enumerate(self.input_adapters):
            self.params_to_optimize.append({"params": self.input_adapters[idx_expert_nn].parameters()})
            self.params_to_optimize.append({"params": self.output_adapters[idx_expert_nn].parameters()})

    def buildOptimizer(self,
                       n_dim: int,
                       params_scheduler: dict,
                       params_opt: dict,
                       trainer_loss=None):
        assert self.params_to_optimize is not None, 'Optimizer has to be constructed only after model declaration.'

        if self.model is None:
            raise RuntimeError("Model has not been declacred before optimizer initialization.")
        # if isinstance(self.model, torch.nn.parallel.DistributedDataParallel):
        #     self.optimizer = DistributedOptimizer()
            
        self.optimizer = set_optimizer(params_opt, self.params_to_optimize)
        self.scheduler = set_scheduler(params_scheduler, self.optimizer)

        if trainer_loss is None:
            self._training_loss = LpLoss(d=n_dim)
        else:
            self._training_loss = trainer_loss

    def to(self, device: str = 'cuda'):
        self.device = device
        self.model.to(device)

    def setLogger(self, filename, logger: Logger = None, log_level=logging.INFO, logger_name: str = "FoundationalFNO"):
        if logger is None:
            self._logger = Logger(
                filename=filename,
                log_level=log_level,
                logger_name=logger_name,
                write_every=1,
                epochs_aggreg=1,
                info_entries=["train_loss", "val_loss", "lr", "local_rank", "global_rank"],
            )
        else:
            self._logger = logger

    def setHistoryLogger(self, log_dir):
        log_dir = Path(log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)

        self._history_csv_path = log_dir / "history.csv"
        self._history_jsonl_path = log_dir / "history.jsonl"

        fieldnames = [
            "epoch",
            "train_loss",
            "val_loss",
            "lr",
            "epoch_seconds",
            "elapsed_seconds",
            "best_val_loss",
            "checkpoint_saved",
        ]

        with open(self._history_csv_path, "w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=fieldnames)
            writer.writeheader()

        with open(self._history_jsonl_path, "w", encoding="utf-8"):
            pass

    def writeEpochHistory(
            self,
            epoch,
            train_loss,
            val_loss,
            lr,
            epoch_seconds,
            checkpoint_saved,
    ):
        if self._history_csv_path is None or self._history_jsonl_path is None:
            return

        elapsed_seconds = time.perf_counter() - self._training_start_time

        record = {
            "epoch": epoch,
            "train_loss": float(train_loss),
            "val_loss": float(val_loss),
            "lr": float(lr) if lr is not None else None,
            "epoch_seconds": float(epoch_seconds),
            "elapsed_seconds": float(elapsed_seconds),
            "best_val_loss": float(self._best_val_loss),
            "checkpoint_saved": bool(checkpoint_saved),
        }

        with open(self._history_csv_path, "a", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=record.keys())
            writer.writerow(record)

        with open(self._history_jsonl_path, "a", encoding="utf-8") as file:
            file.write(json.dumps(record) + "\n")

    def saveModel(self, model_path: Tuple[str, List[str]]): # Union[str, ] 
        if isinstance(self.model, (torch.nn.DataParallel, torch.nn.parallel.DistributedDataParallel)):
            model = self.model.module 
        else:
            model = self.model

        if self._muno_model:
            assert (isinstance(model_path, str) or
                    (isinstance(model_path, tuple) and (len(model_path) == 3 or len(model_path) == 3))), \
                'Saving lifting-main part-projection model requires tuple of str arg with len 3'
            assert isinstance(model, Muno), \
                f'Somehow, using non-Muno model in the Muno case, instead got {type(model)}.'
            model.save(model_path)

        else:
            assert isinstance(model_path, str), 'Saving of a single model requires a single path str argument'
            torch.save(obj=model, f=model_path, pickle_module=dill, **self._SAVE_LOAD_PARAMS)


    def loadModel(self, model_path: Union[str, Tuple[None, str, Tuple[str]]], # use_data_parallel: bool = False, devices: Union[int, List[int]] = [], 
                  **_SAVE_LOAD_PARAMS):
        if isinstance(model_path, str):
            self.model = torch.load(f=model_path, pickle_module=dill, **_SAVE_LOAD_PARAMS)
        else:
            self.model = Muno.load(f=model_path, **_SAVE_LOAD_PARAMS)

    def loadData(self, file):
        pass

    def train(self, train_loader: MultiPhysicsDataset, val_loader: MultiPhysicsDataset,
              train_epochs: int, data_processor: Union[list, DataProcessor] = None, GA_size: int = 4):
        '''
        refactored from train_loader: Union[DataLoader, list], val_loader: Union[DataLoader, list] to 
        train_loader: muno.data.benchmarks.datasets.MultiPhysicsDataset, 
        val_loader: muno.data.benchmarks.datasets.MultiPhysicsDataset,
        '''
        # track number of training examples in batch
        self.n_samples = len(train_loader)
        self.n_samples_val = len(val_loader)

        self._training_start_time = time.perf_counter()

        log_dir = Path(self._logger._filename).parent
        self.setHistoryLogger(log_dir)

        best_train_loss = np.inf

        n_params = sum(p.numel() for p in self.model.parameters())
        init_log = 'Initializing training of model of type' + \
                    ' {} | epochs: {} | n params: {}'.format(type(self.model),
                                                            train_epochs,
                                                            n_params)

        self._logger.write(init_log)

        for epoch in range(train_epochs):
            train_loss, val_loss = self.trainSingleEpoch(
                epoch,
                train_loader,
                val_loader,
                self._training_loss,
                data_processor,
            )

            if train_loss < best_train_loss:
                best_train_loss = train_loss

            if epoch == train_epochs:
                self.logTraining(train_loss=train_loss, val_loss=val_loss, lr=0)

        return self.model

    def trainSingleEpoch(self, epoch, train_loader: List[DataLoader], val_loader: List[DataLoader],
                         training_loss, data_processor=None,
                         GA_size: int = 4):
        """Train self.model for one epoch and return synchronized (train_loss, val_loss)."""
        epoch_start_time = time.perf_counter()

        self.onEpochStart(epoch)

        is_ddp = isinstance(self.model, torch.nn.parallel.DistributedDataParallel)
        is_dist = dist.is_available() and dist.is_initialized()

        # Ensure DistributedSampler reshuffles every epoch.
        if hasattr(train_loader, "sampler") and hasattr(train_loader.sampler, "set_epoch"):
            train_loader.sampler.set_epoch(epoch)

        self.model.train()
        if data_processor is not None:
            data_processor.train()

        n_batches = len(train_loader)
        accumulation_steps = max(int(self.gradient_accumulation_steps), 1)

        train_loss_sum = 0.0
        train_fine_samples = 0
        window_bad = torch.zeros(1, dtype=torch.int32, device=self.device)

        self.optimizer.zero_grad(set_to_none=True)

        for idx, sample in enumerate(train_loader):
            is_step = ((idx + 1) % accumulation_steps == 0) or ((idx + 1) == n_batches)
            window_start = (idx // accumulation_steps) * accumulation_steps
            window_size = min(accumulation_steps, n_batches - window_start)

            # Delay DDP gradient all-reduce until the final micro-batch of each accumulation window.
            sync_ctx = self.model.no_sync() if (is_ddp and not is_step) else nullcontext()

            with sync_ctx:
                loss = self.trainOneBatch(
                    epoch, idx,
                    sample,
                    training_loss,
                    data_processor,
                    training=True,
                )

                loss_is_finite = bool(torch.isfinite(loss.detach()).item())
                if loss_is_finite:
                    train_loss_sum += loss.detach().item()
                    train_fine_samples += 1
                else:
                    window_bad.fill_(1)
                    warnings.warn(
                        f"Non-finite train loss at epoch {epoch}, batch {idx} "
                        f"on rank {self.global_rank}: {loss.detach().item()}"
                    )

                # On a synced DDP step (is_step=True), forward() armed DDP's reducer,
                # so backward() must still run to keep DDP's state machine intact;
                # any corrupted grads are discarded below before optimizer.step().
                if loss_is_finite or (is_ddp and is_step):
                    scaled_loss = loss / window_size
                    scaled_loss.backward()

            if is_step:
                # Also catch non-finite gradients produced by a finite loss (e.g. sqrt(0) in rmse).
                if window_bad.item() == 0:
                    for p in self.model.parameters():
                        if p.grad is not None and not torch.isfinite(p.grad).all():
                            window_bad.fill_(1)
                            break

                if is_dist:
                    dist.all_reduce(window_bad, op=dist.ReduceOp.MAX)

                if window_bad.item() == 0:
                    self.optimizer.step()
                    sparsifyMuno(
                        self.model,
                        self._sparsity_threshold,
                        self._enforce_channel_sparsity,
                    )
                elif self.global_rank == 0:
                    warnings.warn(
                        f"Skipped optimizer step at epoch {epoch}, batch {idx} "
                        f"due to non-finite loss or gradients on at least one rank."
                    )

                self.optimizer.zero_grad(set_to_none=True)
                window_bad.zero_()

        train_stats = torch.tensor(
            [train_loss_sum, float(train_fine_samples)],
            dtype=torch.float64,
            device=self.device,
        )
        if is_dist:
            dist.all_reduce(train_stats, op=dist.ReduceOp.SUM)
        train_loss = (train_stats[0] / train_stats[1].clamp_min(1.0)).item()

        lr = None
        for pg in self.optimizer.param_groups:
            lr = pg["lr"]

        self.model.eval()
        if data_processor is not None:
            data_processor.eval()

        val_loss_sum = 0.0
        val_fine_samples = 0
        with torch.no_grad():
            for idx, sample in enumerate(val_loader):
                loss = self.trainOneBatch(
                    epoch, idx, sample, training_loss,
                    data_processor, training=False,
                )
                if not torch.isfinite(loss.detach()).item():
                    warnings.warn(
                        f"Non-finite val loss at epoch {epoch}, batch {idx} "
                        f"on rank {self.global_rank}: {loss.detach().item()}"
                    )
                    continue

                val_loss_sum += loss.detach().item()
                val_fine_samples += 1

        val_stats = torch.tensor(
            [val_loss_sum, float(val_fine_samples)],
            dtype=torch.float64,
            device=self.device,
        )
        if is_dist:
            dist.all_reduce(val_stats, op=dist.ReduceOp.SUM)
        val_loss = (val_stats[0] / val_stats[1].clamp_min(1.0)).item()

        if self.scheduler is not None:
            if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                self.scheduler.step(val_loss)
            else:
                self.scheduler.step()

        self.logTraining(
            val_loss=val_loss,
            train_loss=train_loss,
            lr=lr,
            local_rank=self.local_rank,
            global_rank=self.global_rank,
        )

        checkpoint_saved = self.onEpochEnd(val_loss=val_loss)
        epoch_seconds = time.perf_counter() - epoch_start_time

        self.writeEpochHistory(
            epoch=epoch,
            train_loss=train_loss,
            val_loss=val_loss,
            lr=lr,
            epoch_seconds=epoch_seconds,
            checkpoint_saved=checkpoint_saved,
        )

        return train_loss, val_loss

    def logTraining(self, val_loss, train_loss, lr, local_rank: int = 0, global_rank: int = 0):
        self._logger.write(
            {
                "train_loss": train_loss,
                "val_loss": val_loss,
                "lr": lr,
                "local_rank": local_rank,
                "global_rank": global_rank
            }
        )

    def onEpochStart(self, *args, **kwargs):
        """
        Stub for implementing additional logick!
        """
        pass

    @property
    def save_paths(self):
        return self._save_paths

    @save_paths.setter
    def save_paths(self, paths):
        # if self._muno_model:
        #     assert isinstance(paths, (tuple, list)), \
        #         "Save paths have to be tuple/list in case of a multiple adapter model."
            
        #     assert isinstance(paths[1], str), \
        #         "Save path for a core has to be a string in case of a multiple adapter model."

        #     assert all(isinstance(paths[idx], (tuple, list)) for idx in [0, 2]), \
        #         "Save paths for adapters have to be passed as list/tuple of strings."

        # else:
        #     assert isinstance(paths, str), \
        #         "Save paths have to be strings in case of a single model."
        self._save_paths = paths


    def visualizeDatasetTrajectories(self, prefix: str, predictions: Dict[int, torch.Tensor], 
                                     references: Dict[int, Dict[str, torch.Tensor]] = None,
                                     batch_indexes: Dict[int, int] = None) -> None:
        """
        Visualize the passed trajectories.
        """
        assert batch_indexes.keys() == predictions.keys(), \
            "Batch indexes have to be passed as dictionary with keys, same as predictions keys."
        if self.local_rank != 0 or not self._sample_vis_path:
            # print(f'Not visualizing: rank - {self.local_rank} and path - {self._sample_vis_path}')
            return None

        for key, prediction in predictions.items():
            for chan_idx in range(prediction.shape[1]):
                filename = os.path.join(self._sample_vis_path, f"Viz_{prefix}_phys_{key}_chan_{chan_idx}")
                title = f"Prediction: {prefix} {key}, channel: {chan_idx}"

                ref = references[key]["y"][batch_indexes[key], chan_idx, -1] if references is not None else None
                if prediction.ndim == 5:    # B - C - T - X - Y
                    Heatmap(prediction[batch_indexes[key], chan_idx, -1], ref, title = title,
                            filename = filename, save_only = True, **self._visualize_kwargs)
                elif prediction.ndim == 6: # B  - C  - T  - X  - Y  - Z
                    x_mid = int(prediction.shape[3] // 2)
                    Heatmap(prediction[batch_indexes[key], chan_idx, -1, x_mid], ref, title = title,
                            filename = filename, save_only = True, **self._visualize_kwargs)
                else:
                    warnings.warn(f"Trying to visualize data of unexpected dimension: expected 5 or 6, matching")


    def onEpochEnd(self, *args, **kwargs):
        """
        Save model checkpoint when validation loss improves.
        Returns True if a checkpoint was saved on this epoch.
        """
        if self.local_rank != 0:
            return False

        checkpoint_saved = False

        if kwargs["val_loss"] < self._best_val_loss:
            self._best_val_loss = kwargs["val_loss"]
            checkpoint_saved = True

            directory = Path(self._backup_loc)
            directory.mkdir(parents=True, exist_ok=True)

            self.saveModel(self.save_paths)

        return checkpoint_saved


    def trainOneBatch(self, epoch_idx, batch_idx, sample, training_loss, data_processor=None, training: bool = False):
        """Run one batch of input through model
           and return training loss on outputs

        Parameters
        ----------
        idx : int
            index of batch within train_loader
        sample : tuple(torch.Tensor, torch.Tensor, int)
            data tuple holding one batch

        Returns
        -------
        loss: float | Tensor
            float value of training loss
        """
        assert isinstance(sample, dict), 'Sample has to be passed as dict.'
        test_key = list(sample.keys())[0]
        assert isinstance(sample[test_key], dict), \
            'A sample, obtained for a single-physics dataset has to be a dict.'

        for key in sample.keys():    
            sample[key]["x"] = sample[key]["x"].to(self.device)
            sample[key]["y"] = sample[key]["y"].to(self.device)

            if "mask" in sample[key].keys():
                sample[key]["mask"] = sample[key]["mask"].to(self.device)

        if data_processor is not None:
            if isinstance(sample, dict):
                sample = data_processor.preprocess(sample, training=training)
            else:
                warnings.warn('Possibly, incorrect type of model input')

        if self.mixed_precision:
            raise NotImplementedError('No mixed precision functionality implemented!')
        else:
            out = self.model({key: sample[key]["x"] for key in sample})

        if data_processor is not None:
            out, sample = data_processor.postprocess(out, sample, training=training)

        mask = {bkey: (sample[bkey]["mask"] if "mask" in sample[bkey] else None) for bkey in sample.keys()}

        if batch_idx == 0:
            prefix = f'train_{epoch_idx}' if training else f'val_{epoch_idx}'
            self.visualizeDatasetTrajectories(prefix, out, sample, {idx : 0 for idx in out.keys()})

        if self.mixed_precision:
            with torch.autocast(device_type=self.autocast_device_type):
                if isinstance(training_loss, list):
                    loss = reduce(torch.add, [reduce(torch.add, 
                                                     [loss_func(out[bkey], sample[bkey]["y"], mask[bkey]) for loss_func in training_loss]) 
                                  for bkey in sample.keys()]) / len(sample.keys())
                else:
                    loss = reduce(torch.add, [training_loss(out[bkey], sample[bkey]["y"], mask[bkey]) for bkey in sample.keys()])/\
                        len(sample.keys())
        else:
            if isinstance(training_loss, list):
                loss = reduce(torch.add, [reduce(torch.add,
                                                 [loss_func(out[bkey], sample[bkey]["y"], mask[bkey]) for loss_func in training_loss])\
                              for bkey in sample.keys()]) / len(sample.keys())
            else:
                loss = reduce(torch.add, [training_loss(out[bkey], sample[bkey]["y"], mask[bkey]) for bkey in sample.keys()])/\
                    len(sample.keys())

        return loss

    def finetune(self):
        pass
