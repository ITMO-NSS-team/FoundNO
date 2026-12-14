from typing import Dict, List, Union
from math import prod
import pickle

# from muno.data.data.utils import count_tensor_params
from muno.data.data.transforms.base_transforms import Transform, DictTransform
import torch
import torch.distributed as dist


def masked_std(arg: torch.Tensor, mask: torch.Tensor, mean: torch.Tensor = None, n_elements=None):
    # Assume, the input has shape of [B, C, T, X, ...]
    # The result is expected to follow the shapes of [B, C, 1, ... 1]

    dim = [0, ] + list(range(2, arg.ndim))
    if n_elements is None:
        n_elements = torch.count_nonzero(mask)

    if mean is None:
        mean = (torch.sum(arg * mask, dim=dim, keepdim=True) / n_elements)
    return torch.sqrt(torch.sum(mask * torch.square(arg - mean), dim=dim, keepdim=True) / n_elements)


def setPrecision(arg, precision):
    if isinstance(arg, torch.Tensor):
        arg = arg.to(precision)
    return arg


def _normalize_reduce_dims(ndim: int, dim) -> List[int]:
    if dim is None:
        return list(range(ndim))
    if isinstance(dim, int):
        dim = [dim]
    return sorted({d % ndim for d in dim})


def _batch_chan_stats(batch: torch.Tensor, mask: torch.Tensor = None, dim=None):
    """Compute exact (n_batch, batch_mean, batch_m2) in float64 along `dim`."""
    reduce_dims = _normalize_reduce_dims(batch.ndim, dim)
    x = batch.to(torch.float64)

    if mask is None:
        n_val = 1
        for d in reduce_dims:
            n_val *= x.shape[d]
        n_batch = torch.tensor(float(n_val), dtype=torch.float64, device=x.device)
        batch_mean = torch.mean(x, dim=reduce_dims, keepdim=True)
        batch_m2 = torch.sum(torch.square(x - batch_mean), dim=reduce_dims, keepdim=True)
        return n_batch, batch_mean, batch_m2

    m = mask.to(device=x.device, dtype=torch.float64)
    while m.ndim < x.ndim:
        m = m.unsqueeze(0)
    m_bcast = m.expand_as(x)
    n_batch = torch.sum(m_bcast, dim=reduce_dims, keepdim=True)
    safe_n = n_batch.clamp_min(1.0)
    batch_mean = torch.sum(x * m_bcast, dim=reduce_dims, keepdim=True) / safe_n
    batch_m2 = torch.sum(m_bcast * torch.square(x - batch_mean), dim=reduce_dims, keepdim=True)
    return n_batch, batch_mean, batch_m2


def iterativeMean(batch: torch.Tensor, mask: torch.Tensor, prev_mean=0, n_prev_elem: int = 0,
                  n_batch_elem: int = None, dim=None):
    reduce_dims = _normalize_reduce_dims(batch.ndim, dim)
    n_batch, batch_mean, _ = _batch_chan_stats(batch, mask, dim=reduce_dims)
    if n_batch_elem is not None:
        n_batch = torch.as_tensor(n_batch_elem, dtype=torch.float64, device=batch.device)
    n_prev = torch.as_tensor(n_prev_elem, dtype=torch.float64, device=batch.device)
    prev_mean_t = torch.as_tensor(prev_mean, dtype=torch.float64, device=batch.device)

    n_updated = n_prev + n_batch
    safe_n = n_updated.clamp_min(1.0)
    mean = prev_mean_t + (batch_mean - prev_mean_t) * (n_batch / safe_n)
    return n_updated, mean


def iterativeSTD(batch: torch.Tensor, mask: torch.Tensor = None,
                 prev_mean=0, updated_mean=None,
                 prev_std=1., n_prev_elem: int = 0,
                 n_batch_elem: int = None, dim=None):
    reduce_dims = _normalize_reduce_dims(batch.ndim, dim)
    n_batch, batch_mean, batch_m2 = _batch_chan_stats(batch, mask, dim=reduce_dims)
    if n_batch_elem is not None:
        n_batch = torch.as_tensor(n_batch_elem, dtype=torch.float64, device=batch.device)
    n_prev = torch.as_tensor(n_prev_elem, dtype=torch.float64, device=batch.device)
    prev_mean_t = torch.as_tensor(prev_mean, dtype=torch.float64, device=batch.device)
    prev_std_t = torch.as_tensor(prev_std, dtype=torch.float64, device=batch.device)

    n_updated = n_prev + n_batch
    safe_n = n_updated.clamp_min(1.0)
    if updated_mean is None:
        updated_mean_t = prev_mean_t + (batch_mean - prev_mean_t) * (n_batch / safe_n)
    else:
        updated_mean_t = torch.as_tensor(updated_mean, dtype=torch.float64, device=batch.device)

    delta_prev = updated_mean_t - prev_mean_t
    delta_batch = batch_mean - updated_mean_t
    m2_total = (
        torch.square(prev_std_t) * n_prev
        + n_prev * torch.square(delta_prev)
        + batch_m2
        + n_batch * torch.square(delta_batch)
    )
    std = torch.sqrt(torch.clamp_min(m2_total / safe_n, 0.0))
    return n_updated, std


def count_tensor_params(tensor: torch.Tensor, dims=None):
    """Returns the number of parameters (elements) in a single tensor, optionally, along certain dimensions only

    Parameters
    ----------
    tensor : torch.tensor
    dims : int list or None, default is None
        if not None, the dimensions to consider when counting the number of parameters (elements)

    Notes
    -----
    One complex number is counted as two parameters (we count real and imaginary parts)'
    """
    if dims is None:
        dims = list(tensor.shape)
    else:
        dims = [tensor.shape[d] for d in dims]
    n_params = prod(dims)
    if tensor.is_complex():
        return 2 * n_params
    return n_params


class Normalizer(Transform):
    def __init__(self, mean, std, eps=1e-6):
        self.mean = mean
        self.std = std
        self.eps = eps

    def transform(self, data):
        return (data - self.mean) / (self.std + self.eps)

    def inverse_transform(self, data):
        return (data * (self.std + self.eps)) + self.mean

    def cuda(self):
        self.mean = self.mean.cuda()
        self.std = self.std.cuda()
        return self

    def cpu(self):
        self.mean = self.mean.cpu()
        self.std = self.std.cpu()
        return self

    def to(self, *args, **kwargs):
        self.mean = self.mean.to(*args, **kwargs)
        self.std = self.std.to(*args, **kwargs)
        return self


class UnitGaussianNormalizer(Transform):
    """
    UnitGaussianNormalizer normalizes data to be zero mean and unit std.
    """

    def __init__(self, mean=None, std=None, eps=1e-7, dim=None, mask=None):
        """
        mean : torch.tensor or None
            has to include batch-size as a dim of 1
            e.g. for tensors of shape ``(batch_size, channels, height, width)``,
            the mean over height and width should have shape ``(1, channels, 1, 1)``
        std : torch.tensor or None
        eps : float, default is 1e-7
            for safe division by the std
        dim : int list, default is None
            if not None, dimensions of the data to reduce over to compute the mean and std.

            .. important::

                Has to include the batch-size (typically 0).
                For instance, to normalize data of shape ``(batch_size, channels, height, width)``
                along batch-size, height and width, pass ``dim=[0, 2, 3]``

        mask : torch.Tensor or None, default is None
            If not None, a tensor with the same size as a sample,
            with value 0 where the data should be ignored and 1 everywhere else

        Notes
        -----
        The resulting mean will have the same size as the input MINUS the specified dims.
        If you do not specify any dims, the mean and std will both be scalars.

        Returns
        -------
        UnitGaussianNormalizer instance
        """
        super().__init__()

        self.register_buffer("mean", mean)
        self.register_buffer("std", std)
        self.register_buffer("mask", mask)

        self.eps = eps
        if mean is not None:
            self.ndim = mean.ndim
        if isinstance(dim, int):
            dim = [dim]
        self.dim = dim
        self.n_elements = 0
        self._mean_f64 = None
        self._m2_f64 = None
        self._n_elements_f64 = None
        self._stat_dtype = mean.dtype if mean is not None else torch.float32

    def fit(self, data_batch):
        self.n_elements = 0
        self._mean_f64 = None
        self._m2_f64 = None
        self._n_elements_f64 = None
        self.update_mean_std(data_batch)

    def partial_fit(self, data_batch, batch_size=None):
        if 0 in list(data_batch.shape):
            return

        # Backward compatibility: callers passing an unbatched single sample
        # (ndim <= max(dim)) previously relied on batch_size=1 unsqueezing dim 0.
        if self.dim is not None and data_batch.ndim <= max(self.dim):
            data_batch = data_batch.unsqueeze(0)

        if batch_size is None or batch_size >= data_batch.shape[0]:
            if self._n_elements_f64 is not None:
                self.incremental_update_mean_std(data_batch)
            else:
                self.update_mean_std(data_batch)
            return

        count = 0
        n_samples = data_batch.shape[0]
        while count < n_samples:
            samples = data_batch[count: count + batch_size]
            if self._n_elements_f64 is not None:
                self.incremental_update_mean_std(samples)
            else:
                self.update_mean_std(samples)
            count += batch_size

    def _finalize_from_f64(self):
        safe_n = self._n_elements_f64.clamp_min(1.0)
        std_f64 = torch.sqrt(torch.clamp_min(self._m2_f64 / safe_n, 0.0))
        self.mean = self._mean_f64.to(self._stat_dtype)
        self.std = std_f64.to(self._stat_dtype)
        self.n_elements = self._n_elements_f64

    def update_mean_std(self, data_batch):
        self.ndim = data_batch.ndim
        self._stat_dtype = data_batch.dtype if data_batch.is_floating_point() else torch.float32

        n_batch, batch_mean, batch_m2 = _batch_chan_stats(
            data_batch, self.mask, dim=self.dim
        )
        self._n_elements_f64 = n_batch
        self._mean_f64 = batch_mean
        self._m2_f64 = batch_m2
        self._finalize_from_f64()

    def incremental_update_mean_std(self, data_batch):
        if self._n_elements_f64 is None:
            self.update_mean_std(data_batch)
            return

        n_batch, batch_mean, batch_m2 = _batch_chan_stats(
            data_batch, self.mask, dim=self.dim
        )
        device = batch_mean.device
        n_prev = self._n_elements_f64.to(device=device, dtype=torch.float64)
        mean_prev = self._mean_f64.to(device=device, dtype=torch.float64)
        m2_prev = self._m2_f64.to(device=device, dtype=torch.float64)

        n_new = n_prev + n_batch
        safe_n = n_new.clamp_min(1.0)
        delta = batch_mean - mean_prev
        mean_new = mean_prev + delta * (n_batch / safe_n)
        m2_new = m2_prev + batch_m2 + torch.square(delta) * (n_prev * n_batch / safe_n)

        self._n_elements_f64 = n_new
        self._mean_f64 = mean_new
        self._m2_f64 = m2_new
        self._finalize_from_f64()

    def sync_distributed(self, device=None, stat_shape=None, stat_dtype=torch.float32):
        """Synchronize running (n, mean, m2) across all DDP ranks via Chan's parallel formula."""
        if not (dist.is_available() and dist.is_initialized()):
            return self

        if device is None:
            if self._mean_f64 is not None:
                device = self._mean_f64.device
            elif self.mean is not None:
                device = self.mean.device
            else:
                device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            device = torch.device(device)

        if self._mean_f64 is None:
            if stat_shape is None:
                raise RuntimeError(
                    "sync_distributed() called on an unfitted UnitGaussianNormalizer "
                    "without stat_shape."
                )
            self._stat_dtype = stat_dtype
            self._mean_f64 = torch.zeros(stat_shape, dtype=torch.float64, device=device)
            self._m2_f64 = torch.zeros(stat_shape, dtype=torch.float64, device=device)
            self._n_elements_f64 = torch.zeros(stat_shape, dtype=torch.float64, device=device)

        local_mean = self._mean_f64.to(device=device, dtype=torch.float64)
        local_m2 = self._m2_f64.to(device=device, dtype=torch.float64)
        local_n = self._n_elements_f64.to(device=device, dtype=torch.float64)
        if local_n.shape != local_mean.shape:
            local_n = local_n.expand_as(local_mean).clone()

        # Pass 1: exact global count and global mean.
        global_n = local_n.clone()
        weighted_sum = local_mean * local_n
        dist.all_reduce(global_n, op=dist.ReduceOp.SUM)
        dist.all_reduce(weighted_sum, op=dist.ReduceOp.SUM)

        safe_global_n = global_n.clamp_min(1.0)
        global_mean = weighted_sum / safe_global_n

        # Pass 2: exact global centered sum of squares without cancellation.
        shifted_m2 = local_m2 + local_n * torch.square(local_mean - global_mean)
        dist.all_reduce(shifted_m2, op=dist.ReduceOp.SUM)

        # Broadcast rank 0 results so buffers are bitwise identical across all ranks.
        dist.broadcast(global_n, src=0)
        dist.broadcast(global_mean, src=0)
        dist.broadcast(shifted_m2, src=0)

        self._n_elements_f64 = global_n
        self._mean_f64 = global_mean
        self._m2_f64 = shifted_m2
        self._finalize_from_f64()
        return self

    def transform(self, x):
        return (x - self.mean) / (self.std + self.eps)  # * self.mask)

    def inverse_transform(self, x):
        return x * (self.std + self.eps) + self.mean  # * self.mask)

    def forward(self, x):
        return self.transform(x)

    def cuda(self):
        if self.mean is not None:
            self.mean = self.mean.cuda()
        if self.std is not None:
            self.std = self.std.cuda()
        if self.mask is not None:
            self.mask = self.mask.cuda()
        return self

    def cpu(self):
        if self.mean is not None:
            self.mean = self.mean.cpu()
        if self.std is not None:
            self.std = self.std.cpu()
        if self.mask is not None:
            self.mask = self.mask.cpu()
        return self

    def to(self, *args, **kwargs):
        if self.mask is not None:
            self.mask = self.mask.to(*args, **kwargs)
        if self.mean is not None:
            self.mean = self.mean.to(*args, **kwargs)
        if self.std is not None:
            self.std = self.std.to(*args, **kwargs)
        return self

    @classmethod
    def from_dataset(cls, dataset, dim=None, keys=None, mask=None):
        """Return a dictionary of normalizer instances, fitted on the given dataset

        Parameters
        ----------
        dataset : pytorch dataset
            each element must be a dict {key: sample}
            e.g. {'x': input_samples, 'y': target_labels}
        dim : int list, default is None
            * If None, reduce over all dims (scalar mean and std)
            * Otherwise, must include batch-dimensions and all over dims to reduce over
        keys : str list or None
            if not None, a normalizer is instanciated only for the given keys
        """
        for i, data_dict in enumerate(dataset):
            if not i:
                if not keys:
                    keys = data_dict.keys()
        instances = {key: cls(dim=dim, mask=mask) for key in keys}
        for i, data_dict in enumerate(dataset):
            for key, sample in data_dict.items():
                if key in keys:
                    instances[key].partial_fit(sample.unsqueeze(0))
        return instances

    def to_file(self, filename):
        assert 'pkl' in filename, 'Incorrect filename'

        saved_dict = {'mask': self.mask, 'mean': self.mean, 'std': self.std}
        with open(filename, 'wb') as f:
            pickle.dump(saved_dict, f)

    def from_file(self, filename):
        assert 'pkl' in filename, 'Incorrect filename'
        with open(filename, 'rb') as f:
            loaded_dict = pickle.load(f)

        assert ('mean' in loaded_dict.keys()) and ('std' in loaded_dict.keys()), 'Missing mean and std from loaded norm. dict'
        self.mean = loaded_dict['mean']
        self.std = loaded_dict['std']
        if 'mask' in loaded_dict.keys():
            self.mask = loaded_dict['mask']
        else:
            self.mask = None


class DictUnitGaussianNormalizer(DictTransform):
    """DictUnitGaussianNormalizer composes
    DictTransform and UnitGaussianNormalizer to normalize different
    fields of a model output tensor to Gaussian distributions w/
    mean 0 and unit variance.

        Parameters
        ----------
        normalizer_dict : Dict[str, UnitGaussianNormalizer]
            dictionary of normalizers, keyed to fields
        input_mappings : Dict[slice]
            slices of input tensor to grab per field, must share keys with above
        return_mappings : Dict[slice]
            _description_
        """

    def __init__(self,
                 normalizer_dict: Dict[str, UnitGaussianNormalizer],
                 input_mappings: Dict[str, slice],
                 return_mappings: Dict[str, slice]):
        assert set(normalizer_dict.keys()) == set(input_mappings.keys()), \
            "Error: normalizers and model input fields must be keyed identically"
        assert set(normalizer_dict.keys()) == set(return_mappings.keys()), \
            "Error: normalizers and model output fields must be keyed identically"

        super().__init__(transform_dict=normalizer_dict,
                         input_mappings=input_mappings,
                         return_mappings=return_mappings)

    @classmethod
    def from_dataset(cls, dataset, dim=None, keys=None, mask=None):
        """Return a dictionary of normalizer instances, fitted on the given dataset

        Parameters
        ----------
        dataset : pytorch dataset
            each element must be a dict {key: sample}
            e.g. {'x': input_samples, 'y': target_labels}
        dim : int list, default is None
            * If None, reduce over all dims (scalar mean and std)
            * Otherwise, must include batch-dimensions and all over dims to reduce over
        keys : str list or None
            if not None, a normalizer is instanciated only for the given keys
        """
        for i, data_dict in enumerate(dataset):
            if not i:
                if not keys:
                    keys = data_dict.keys()
        instances = {key: cls(dim=dim, mask=mask) for key in keys}
        for i, data_dict in enumerate(dataset):
            for key, sample in data_dict.items():
                if key in keys:
                    instances[key].partial_fit(sample.unsqueeze(0))
        return instances


class MultiphysicsUnitGaussianNormalizer(Transform):
    """Multiphysics version of UnitGaussianNormalizer"""

    def __init__(self, num: int, dim: Union[Dict[int, List[int]], List[int]], key: str = 'x'):
        self._key = key

        if isinstance(dim, list):
            assert len(dim) == num, 'Length of passed dimensions mismatch number of preprocessors.'

        super().__init__()
        self.normalizers = {i: UnitGaussianNormalizer(dim=dim[i]) for i in range(num)}

    def __len__(self):
        return len(self.normalizers)

    def assertions(self, data_batch: dict):
        assert isinstance(data_batch, dict), \
            'in MultiphysicsUnitGaussianNormalizer inputs should be passed as a DICT of samples, \
             where key - id of physics, all vals - dicts {"x": ..., "y": ...}.'
        assert all([isinstance(subbatch, dict) for subbatch in data_batch.values()]), \
            f'in MultiphysicsUnitGaussianNormalizer inputs should be passed as a dict of samples, \
              where key - id of physics, all vals - DICTs ("x": ..., "y": ...). Instead got \
              {[type(subbatch) for subbatch in data_batch.values()]}'
        return

    def fit(self, data_batch: dict):
        self.assertions(data_batch)

        for idx, subbatch in data_batch.items():
            self.normalizers[idx].fit(subbatch[self._key])

    def partial_fit(self, data_batch: dict, batch_size: int = None):
        self.assertions(data_batch)

        for idx, subbatch in data_batch.items():
            self.normalizers[idx].partial_fit(subbatch[self._key], batch_size=batch_size)

    def sync_distributed(self, device=None, stat_shapes=None, stat_dtypes=None):
        for idx in sorted(self.normalizers.keys()):
            shape = stat_shapes[idx] if stat_shapes is not None else None
            dtype = stat_dtypes[idx] if stat_dtypes is not None else torch.float32
            self.normalizers[idx].sync_distributed(
                device=device, stat_shape=shape, stat_dtype=dtype
            )
        return self

    def transform(self, data_batch: dict):
        self.assertions(data_batch)

        for key, val in data_batch.items():
            data_batch[key][self._key] = self.normalizers[key].transform(val[self._key])

        return data_batch

    def inverse_transform(self, data_batch: dict):
        for key, val in data_batch.items():
            data_batch[key] = self.normalizers[key].inverse_transform(val)

        return data_batch

    def to(self, device):
        for key in self.normalizers.keys():
            self.normalizers[key].to(device)
        return self

    def to_file(self, filenames: List[str]):
        assert all(['pkl' in name for name in filenames]), 'Incorrect filename'

        for idx, normalizer in enumerate(self.normalizers.values()):
            normalizer.to_file(filenames[idx])

    def from_file(self, filenames):
        assert all(['pkl' in name for name in filenames]), 'Incorrect filename'
        for idx, normalizer in enumerate(self.normalizers.values()):
            normalizer.from_file(filenames[idx])