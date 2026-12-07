import random


class MultiPhysicsSampler:
    def __init__(
        self,
        dataset_lengths,
        mode="train",
        seed=0,
        epoch=0,
        *,
        sampling="without_replacement",
        task_ids=None,
    ):
        if not isinstance(dataset_lengths, list):
            raise TypeError("dataset_lengths must be a list")
        if not dataset_lengths:
            raise ValueError("Cannot sample from an empty dataset list")
        if any(type(length) is not int for length in dataset_lengths):
            raise TypeError("dataset_lengths must contain integers")
        if any(length < 1 for length in dataset_lengths):
            raise ValueError("Dataset lengths must be positive")
        if mode not in {"train", "eval"}:
            raise ValueError("mode must be train or eval")
        if type(seed) is not int:
            raise TypeError("seed must be an integer")
        if sampling not in {"without_replacement", "with_replacement"}:
            raise ValueError("Unknown sampling policy")

        if task_ids is None:
            task_ids = list(range(len(dataset_lengths)))
        else:
            if (
                not isinstance(task_ids, (list, tuple))
                or len(task_ids) != len(dataset_lengths)
                or any(not isinstance(name, str) or not name for name in task_ids)
            ):
                raise ValueError("task_ids must contain one non-empty name per task")
            if len(set(task_ids)) != len(task_ids):
                raise ValueError("task_ids must be unique")

        self.dataset_lengths = dataset_lengths.copy()
        self.dataset_max_len = max(dataset_lengths)
        self.mode = mode
        self.seed = seed
        self.sampling = sampling
        self.task_ids = tuple(task_ids)
        self.set_epoch(epoch)

    def set_epoch(self, epoch):
        if type(epoch) is not int:
            raise TypeError("epoch must be an integer")
        if epoch < 0:
            raise ValueError("epoch must be non-negative")
        self.epoch = epoch

    def _iter_indices_without_replacement(
        self, dataset_length, num_samples, random_generator
    ):
        if dataset_length < 1:
            raise IndexError("Cannot sample from an empty dataset")
        indices = list(range(dataset_length))
        for sample_idx in range(num_samples):
            if sample_idx % dataset_length == 0:
                random_generator.shuffle(indices)
            yield indices[sample_idx % dataset_length]

    def _iter_indices_with_replacement(
        self, dataset_length, num_samples, random_generator
    ):
        if dataset_length < 1:
            raise IndexError("Cannot sample from an empty dataset")
        indices = list(range(dataset_length))
        random_generator.shuffle(indices)

        # Visit every example once; sample additional examples with replacement.
        for sample_idx in range(num_samples):
            if sample_idx < dataset_length:
                yield indices[sample_idx]
            else:
                yield random_generator.randrange(dataset_length)

    def __iter__(self):
        if self.mode == "eval":
            for index in range(self.dataset_max_len):
                yield {
                    task_idx: index
                    for task_idx, length in enumerate(self.dataset_lengths)
                    if index < length
                }
            return

        build_indices = (
            self._iter_indices_without_replacement
            if self.sampling == "without_replacement"
            else self._iter_indices_with_replacement
        )
        generators = {}
        for task_idx, length in enumerate(self.dataset_lengths):
            rng = random.Random(
                f"{self.seed}:{self.epoch}:{self.task_ids[task_idx]}"
            )
            generators[task_idx] = build_indices(
                length, self.dataset_max_len, rng
            )

        for _ in range(self.dataset_max_len):
            yield {
                task_idx: next(generator)
                for task_idx, generator in generators.items()
            }

    def __len__(self):
        return self.dataset_max_len