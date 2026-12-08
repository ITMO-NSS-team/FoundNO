import copy
from collections.abc import Mapping
from pathlib import Path

from torch.utils.data import BatchSampler, default_collate

from muno.agents.spatial_agents.spatial_data import SpatialDataAgent
from muno.data.benchmarks.sampler import MultiPhysicsSampler


class MultiTaskSpatialData:
    def __init__(
        self,
        run_dir,
        tasks,
        *,
        batch_size=1,
        limits=None,
        seed=42,
        sampling="without_replacement",
        file_paths=None,
        normalization_eps=1e-7,
        netcdf_engine="h5netcdf",
    ):
        if not isinstance(tasks, Mapping) or not tasks:
            raise ValueError("tasks must be a non-empty mapping")
        if any(not isinstance(name, str) or not name for name in tasks):
            raise ValueError("Task names must be non-empty strings")
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        if type(seed) is not int or not 0 <= seed < 2**32:
            raise ValueError("seed must be an integer in [0, 2**32)")
        if sampling not in {"without_replacement", "with_replacement"}:
            raise ValueError("Unknown sampling policy")

        allowed = {"limits", "file_paths", "normalization_eps", "netcdf_engine"}
        for name, options in tasks.items():
            if not isinstance(options, Mapping) or set(options) - allowed:
                raise ValueError(f"{name}: allowed options are {sorted(allowed)}")

        self.run_dir = Path(run_dir).expanduser().resolve()
        self.task_names = tuple(tasks)
        self.batch_size = batch_size
        self.seed = seed
        self.sampling = sampling
        self.agents = {}
        self.loaders = {}

        try:
            for name, options in tasks.items():
                paths = dict(file_paths or {})
                paths.update(options.get("file_paths") or {})
                task_limits = dict(limits or {})
                task_limits.update(options.get("limits") or {})

                agent = SpatialDataAgent(
                    self.run_dir,
                    name,
                    file_paths=paths,
                    normalization_eps=options.get(
                        "normalization_eps", normalization_eps
                    ),
                    netcdf_engine=options.get("netcdf_engine", netcdf_engine),
                )
                self.agents[name] = agent
                self.loaders[name] = agent.make_loaders(
                    batch_size=batch_size,
                    limits=task_limits,
                    seed=seed,
                )

            self.train_lengths = {
                name: len(self.loaders[name]["train"].dataset)
                for name in self.task_names
            }
            self.sampler = MultiPhysicsSampler(
                list(self.train_lengths.values()),
                mode="train",
                seed=seed,
                sampling=sampling,
                task_ids=self.task_names,
            )
        except Exception:
            self.close()
            raise

    def to(self, device):
        for agent in self.agents.values():
            agent.to(device)
        return self

    def __len__(self):
        return (len(self.sampler) + self.batch_size - 1) // self.batch_size

    def iter_train_requests(self, epoch):
        self.sampler.set_epoch(epoch)
        batches = BatchSampler(
            self.sampler,
            batch_size=self.batch_size,
            drop_last=False,
        )
        for queries in batches:
            yield {
                name: [query[task_idx] for query in queries]
                for task_idx, name in enumerate(self.task_names)
            }

    def fetch_train_batch(self, task_name, indices):
        dataset = self.loaders[task_name]["train"].dataset
        return default_collate([dataset[index] for index in indices])

    def evaluation_loader(self, task_name, split):
        if split not in {"val", "test"}:
            raise ValueError("Evaluation split must be val or test")
        return self.loaders[task_name][split]

    def prepare(self, task_name, batch):
        return self.agents[task_name].prepare(batch)

    def decode(self, task_name, prediction):
        return self.agents[task_name].decode(prediction)

    @property
    def manifest(self):
        return {
            "checkpoint_run": str(self.run_dir),
            "task_names": list(self.task_names),
            "seed": self.seed,
            "batch_size": self.batch_size,
            "sampling": self.sampling,
            "train_dataset_lengths": dict(self.train_lengths),
            "train_examples_per_task": len(self.sampler),
            "steps_per_epoch": len(self),
            "tasks": {
                name: copy.deepcopy(agent.manifest)
                for name, agent in self.agents.items()
            },
        }

    def close(self):
        first_error = None
        for agent in self.agents.values():
            try:
                agent.close()
            except Exception as error:
                if first_error is None:
                    first_error = error
        if first_error is not None:
            raise first_error

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
