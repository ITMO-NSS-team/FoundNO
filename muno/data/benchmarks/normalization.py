import random
from typing import Sequence, Union

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, Dataset, Subset

from muno.data import UnitGaussianNormalizer, MultiphysicsUnitGaussianNormalizer
from muno.data.data.transforms.data_processors import DefaultDataProcessor


def _get_dist_info():
    if dist.is_available() and dist.is_initialized():
        return dist.get_rank(), dist.get_world_size()
    return 0, 1


def _rank_batch_limit(max_batches, rank: int, world_size: int):
    """Split a global `max_batches` budget across ranks so sum == max_batches."""
    if max_batches is None:
        return None
    max_batches = int(max_batches)
    if max_batches <= 0:
        return 0
    base, rem = divmod(max_batches, world_size)
    return base + (1 if rank < rem else 0)


def _stat_shape_from_batched(batch_tensor: torch.Tensor):
    return (1, batch_tensor.shape[1]) + (1,) * (batch_tensor.ndim - 2)


def _stat_shape_from_sample(sample_tensor: torch.Tensor):
    return (1, sample_tensor.shape[0]) + (1,) * (sample_tensor.ndim - 1)


def get_channelwise_reduce_dims(batch_tensor):
    if not isinstance(batch_tensor, torch.Tensor):
        raise TypeError(f"Expected torch.Tensor, got {type(batch_tensor)}")
    if batch_tensor.ndim < 3:
        raise ValueError(f"Expected batched tensor [B, C, ...], got shape {tuple(batch_tensor.shape)}")

    return [0] + list(range(2, batch_tensor.ndim))


def get_sample_channelwise_reduce_dims(sample_tensor):
    if not isinstance(sample_tensor, torch.Tensor):
        raise TypeError(f"Expected torch.Tensor, got {type(sample_tensor)}")
    if sample_tensor.ndim < 2:
        raise ValueError(f"Expected sample tensor [C, ...], got shape {tuple(sample_tensor.shape)}")

    # When collated into [B, C, ...], channel is dim 1 and reduced dims are [0, 2, ...].
    return [0] + list(range(2, sample_tensor.ndim + 1))


def fit_unit_gaussian_normalizer(loader, key, device="cuda", max_batches=None):
    rank, world_size = _get_dist_info()
    first_batch = next(iter(loader))
    first_tensor = first_batch[key]
    dim = get_channelwise_reduce_dims(first_tensor)
    stat_shape = _stat_shape_from_batched(first_tensor)
    stat_dtype = first_tensor.dtype if first_tensor.is_floating_point() else torch.float32

    normalizer = UnitGaussianNormalizer(dim=dim)
    local_max_batches = _rank_batch_limit(max_batches, rank, world_size)

    if local_max_batches is None or local_max_batches > 0:
        for batch_idx, batch in enumerate(loader):
            values = batch[key].to(device, non_blocking=True)
            normalizer.partial_fit(values)

            if local_max_batches is not None and batch_idx + 1 >= local_max_batches:
                break

    normalizer.sync_distributed(device=device, stat_shape=stat_shape, stat_dtype=stat_dtype)
    normalizer.to(device)
    return normalizer


def fit_multiphys_unit_gaussian_normalizer(loader, key, device="cuda", max_batches=None):
    rank, world_size = _get_dist_info()
    first_batch = next(iter(loader))

    dims = {i: get_channelwise_reduce_dims(subbatch[key]) for i, subbatch in first_batch.items()}
    stat_shapes = {i: _stat_shape_from_batched(subbatch[key]) for i, subbatch in first_batch.items()}
    stat_dtypes = {
        i: (subbatch[key].dtype if subbatch[key].is_floating_point() else torch.float32)
        for i, subbatch in first_batch.items()
    }

    normalizer = MultiphysicsUnitGaussianNormalizer(num=len(first_batch), dim=dims, key=key)
    local_max_batches = _rank_batch_limit(max_batches, rank, world_size)

    if local_max_batches is None or local_max_batches > 0:
        for batch_idx, batch in enumerate(loader):
            for task_idx, subbatch in batch.items():
                values = subbatch[key].to(device, non_blocking=True)
                normalizer.normalizers[task_idx].partial_fit(values)

            if local_max_batches is not None and batch_idx + 1 >= local_max_batches:
                break

    normalizer.sync_distributed(device=device, stat_shapes=stat_shapes, stat_dtypes=stat_dtypes)
    normalizer.to(device)
    return normalizer


def fit_multiphys_normalizers_from_datasets(
    train_datasets: Sequence[Dataset],
    normalize_x: bool = True,
    normalize_y: bool = True,
    device="cuda",
    max_batches=None,
    batch_size: int = 1,
    num_workers: int = 0,
    seed: int = 0,
):
    """Fit per-task normalizers directly from un-oversampled per-task training datasets.

    `max_batches` is treated as a global batch budget per task across all DDP ranks.
    Each task's indices are deterministically shuffled across the full split before
    capping and strided sharding across ranks, then synchronized via Chan's parallel
    all-reduce formula.
    """
    if not train_datasets:
        raise ValueError("train_datasets must be a non-empty sequence of Datasets.")

    rank, world_size = _get_dist_info()
    batch_size = max(int(batch_size), 1)
    base_seed = 0 if seed is None else int(seed)
    n_tasks = len(train_datasets)

    x_dims, x_shapes, x_dtypes = {}, {}, {}
    y_dims, y_shapes, y_dtypes = {}, {}, {}

    for task_idx, ds in enumerate(train_datasets):
        if len(ds) == 0:
            raise ValueError(f"Training dataset for task {task_idx} is empty.")
        sample0 = ds[0]

        if normalize_x:
            x0 = sample0["x"]
            x_dims[task_idx] = get_sample_channelwise_reduce_dims(x0)
            x_shapes[task_idx] = _stat_shape_from_sample(x0)
            x_dtypes[task_idx] = x0.dtype if x0.is_floating_point() else torch.float32

        if normalize_y:
            y0 = sample0["y"]
            y_dims[task_idx] = get_sample_channelwise_reduce_dims(y0)
            y_shapes[task_idx] = _stat_shape_from_sample(y0)
            y_dtypes[task_idx] = y0.dtype if y0.is_floating_point() else torch.float32

    in_normalizer = (
        MultiphysicsUnitGaussianNormalizer(num=n_tasks, dim=x_dims, key="x")
        if normalize_x
        else None
    )
    out_normalizer = (
        MultiphysicsUnitGaussianNormalizer(num=n_tasks, dim=y_dims, key="y")
        if normalize_y
        else None
    )

    for task_idx, ds in enumerate(train_datasets):
        n_total = len(ds)
        indices = list(range(n_total))
        # Deterministically shuffle so a capped global budget still spans the full split.
        rng = random.Random(base_seed + task_idx)
        rng.shuffle(indices)

        if max_batches is not None:
            global_max_samples = max(int(max_batches), 0) * batch_size
            indices = indices[: min(n_total, global_max_samples)]

        rank_indices = indices[rank::world_size]
        if not rank_indices:
            continue

        task_loader = DataLoader(
            Subset(ds, rank_indices),
            batch_size=batch_size,
            shuffle=False,
            drop_last=False,
            num_workers=num_workers,
        )

        for batch in task_loader:
            if in_normalizer is not None:
                x_vals = batch["x"].to(device, non_blocking=True)
                in_normalizer.normalizers[task_idx].partial_fit(x_vals)
            if out_normalizer is not None:
                y_vals = batch["y"].to(device, non_blocking=True)
                out_normalizer.normalizers[task_idx].partial_fit(y_vals)

    if in_normalizer is not None:
        in_normalizer.sync_distributed(
            device=device, stat_shapes=x_shapes, stat_dtypes=x_dtypes
        )
        in_normalizer.to(device)

    if out_normalizer is not None:
        out_normalizer.sync_distributed(
            device=device, stat_shapes=y_shapes, stat_dtypes=y_dtypes
        )
        out_normalizer.to(device)

    return in_normalizer, out_normalizer


def build_data_processor(
    train_data: Union[DataLoader, Sequence[Dataset]],
    device="cuda",
    normalize_x=True,
    normalize_y=True,
    max_fit_batches=None,
    fit_batch_size: int = 1,
    num_workers: int = 0,
    seed: int = 0,
):
    in_normalizer = None
    out_normalizer = None

    if isinstance(train_data, (list, tuple)):
        if not all(isinstance(ds, Dataset) for ds in train_data):
            raise TypeError(
                "When passing a list/tuple to build_data_processor, all elements must be Dataset instances."
            )
        in_normalizer, out_normalizer = fit_multiphys_normalizers_from_datasets(
            train_datasets=train_data,
            normalize_x=normalize_x,
            normalize_y=normalize_y,
            device=device,
            max_batches=max_fit_batches,
            batch_size=fit_batch_size,
            num_workers=num_workers,
            seed=seed,
        )
    elif isinstance(train_data, DataLoader):
        if normalize_x:
            in_normalizer = fit_multiphys_unit_gaussian_normalizer(
                train_data, key="x", device=device, max_batches=max_fit_batches
            )
        if normalize_y:
            out_normalizer = fit_multiphys_unit_gaussian_normalizer(
                train_data, key="y", device=device, max_batches=max_fit_batches
            )
    else:
        raise TypeError(
            "build_data_processor expects a list/tuple of per-task Datasets or a DataLoader, "
            f"got {type(train_data)}."
        )

    return DefaultDataProcessor(
        in_normalizer=in_normalizer,
        out_normalizer=out_normalizer,
        device=device,
    )


def build_data_processors(train_data, config=None, device="cuda", seed=0):
    assert isinstance(train_data, (DataLoader, list, tuple)), (
        "build_data_processors requires a list/tuple of per-task Datasets or a DataLoader, "
        f"got {type(train_data)}"
    )
    config = {} if config is None else config

    if not config.get("enabled", True):
        return None

    normalize_x = config.get("normalize_x", True)
    normalize_y = config.get("normalize_y", True)
    max_fit_batches = config.get("max_fit_batches")
    fit_batch_size = config.get("fit_batch_size", 1)
    num_workers = config.get("num_workers", 0)

    processor = build_data_processor(
        train_data,
        device=device,
        normalize_x=normalize_x,
        normalize_y=normalize_y,
        max_fit_batches=max_fit_batches,
        fit_batch_size=fit_batch_size,
        num_workers=num_workers,
        seed=seed,
    )

    return processor