import argparse
import copy
import json
from datetime import datetime
from pathlib import Path
import sys
import os

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader
from torch.distributed import init_process_group, destroy_process_group

from torch.nn.parallel import DistributedDataParallel
from torch.utils.data.distributed import DistributedSampler

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(PROJECT_ROOT))

from muno.utils.seed import set_global_seed
from muno.data.benchmarks.config_io import load_yaml_config
from muno.data.benchmarks.multiphysics_loaders import (
    build_multitask_datasets,
    build_multitask_loaders,
    getLoadersChannels,
)

from muno.data.benchmarks.datasets import MultiPhysicsDataset

from muno.data.benchmarks.normalization import build_data_processors
from muno.data.benchmarks.inspections import inspect_tasks
from muno.utils.custom_trainer import Trainer
from muno.utils.training_utils import BalancedRelL2Loss, GenericLoss
from muno.utils.metrics_physical import spectral_nrmse
from muno.utils.metrics import rmse, nrmse
from muno.utils.model_factory import build_model, load_from_dir
from muno.data.benchmarks.evaluation import (
    evaluate_multitask_loaders,
    save_metrics,
)

from muno.models.muno import Muno


def ddp_setup() -> torch.device:
    rank = int(os.environ["LOCAL_RANK"])
    device: torch.device = torch.device(f"cuda:{rank}")
    backend = "nccl"

    init_process_group(backend=backend)
    print(f'For local_rank {rank} device is {device}')
    torch.cuda.set_device(device=device)
    return device


def resolve_path(path):
    path = Path(path)
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def write_run_metadata(output_dir, config_path, config, task_metadata, loader_channels):
    metadata = {
        "config_path": str(config_path),
        "config": config,
        "task_metadata": task_metadata,
        "loader_channels": loader_channels,
    }

    path = output_dir / "run_metadata.json"
    with open(path, "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2, ensure_ascii=False)

    print(f"metadata saved to: {path}")


def save_data_processors(data_processors, output_dir):
    if data_processors is None:
        return

    normalizer_dir = output_dir / "normalizers"
    normalizer_dir.mkdir(parents=True, exist_ok=True)

    if isinstance(data_processors, list):
        for idx, processor in enumerate(data_processors):
            if processor is None:
                continue

            if processor.in_normalizer is not None:
                in_normalizer = copy.deepcopy(processor.in_normalizer).cpu()
                in_normalizer.to_file(str(normalizer_dir / f"input_normalizer_{idx}.pkl"))

            if processor.out_normalizer is not None:
                out_normalizer = copy.deepcopy(processor.out_normalizer).cpu()
                out_normalizer.to_file(str(normalizer_dir / f"output_normalizer_{idx}.pkl"))
    else:
        print(f'data_processors: {data_processors}, in: {data_processors.in_normalizer}, out {data_processors.out_normalizer}')
        if data_processors.in_normalizer is not None:
            in_normalizer = copy.deepcopy(data_processors.in_normalizer)
            in_normalizer.to('cpu')
            in_names = [str(normalizer_dir / f"input_normalizer_{idx}.pkl") for idx in range(len(in_normalizer))]
            in_normalizer.to_file(in_names)

        if data_processors.out_normalizer is not None:
            out_normalizer = copy.deepcopy(data_processors.out_normalizer)
            out_normalizer.to('cpu')
            out_names = [str(normalizer_dir / f"output_normalizer_{idx}.pkl") for idx in range(len(out_normalizer))]
            out_normalizer.to_file(out_names)

    print(f"normalizers saved to: {normalizer_dir}")


def build_optimizer_config(training_config):
    return training_config.get(
        "optimizer",
        {
            "optimizer": "adamw",
            "lr": 1e-3,
            "weight_decay": 1e-5,
        },
    )


def build_scheduler_config(training_config, epochs):
    scheduler_config = training_config.get(
        "scheduler",
        {
            "scheduler": "reducelr",
            "patience": 2,
            "factor": 0.5,
            "min_lr": 1e-6,
        },
    )

    if scheduler_config.get("scheduler") == "cosine":
        scheduler_config["max_cosine_lr_epochs"] = epochs

    return scheduler_config


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default="experiments/configs/pdebench_multiphysics_pretrain.yaml",
        help="Path to YAML experiment config.",
    )
    parser.add_argument("--epochs", type=int, default=None, help="Number of epochs to train the model.")

    parser.add_argument("--core-checkpoint", default=None, help="Path to pre-trained core checkpoints.")
    parser.add_argument("--lift-checkpoint-dir", default=None, help="Path to pre-trained lifting checkpoints.")
    parser.add_argument("--proj-checkpoint-dir", default=None, help="Path to pre-trained projection checkpoints.")
    parser.add_argument("--skip-checkpoint-dir", default=None, help="Path to pre-trained skip checkpoints.")

    parser.add_argument("--run-name", default=None, help="Name, with which the training results will be stored.")
    parser.add_argument("--output-root", default=None)
    return parser.parse_args()


def loadData(task_configs, seed=None):
    train_set, val_set, test_set, task_metadata = build_multitask_datasets(task_configs, seed=seed)
    return train_set, val_set, test_set, task_metadata


def main():
    device = ddp_setup()

    args = parse_args()

    config_path = resolve_path(args.config)
    config = load_yaml_config(config_path)
    seed = None
    seed_config = config.get("seed", {})

    if seed_config.get("value") is not None:
        seed = set_global_seed(
            seed_config["value"],
            deterministic=seed_config.get("deterministic", False),
        )
        print(f"seed: {seed}")

    sampler_seed = 0 if seed is None else int(seed)

    training_config = config.get("training", {})
    model_config = config.get("model", {})

    epochs = args.epochs if args.epochs is not None else training_config.get("epochs", 1)

    output_config = config.get("output", {})
    output_root = (
        args.output_root
        if args.output_root is not None
        else output_config.get("root", "runs")
    )

    local_rank = int(os.environ["LOCAL_RANK"])
    global_rank = dist.get_rank()
    world_size = dist.get_world_size()
    print(f'Local rank: {local_rank} | Global rank: {global_rank}/{world_size}')

    if global_rank == 0:
        run_prefix = args.run_name if args.run_name is not None else config_path.stem
        run_name = f"{run_prefix}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        output_dir = resolve_path(output_root) / run_name
        checkpoint_dir = output_dir / "checkpoints"
        log_dir = output_dir / "logs"

        checkpoint_dir.mkdir(parents=True, exist_ok=True)

        checkpoint_core_dir = checkpoint_dir / "core"
        checkpoint_core_dir.mkdir(parents=True, exist_ok=True)

        checkpoint_lift_dir = checkpoint_dir / "lift"
        checkpoint_lift_dir.mkdir(parents=True, exist_ok=True)

        checkpoint_proj_dir = checkpoint_dir / "proj"
        checkpoint_proj_dir.mkdir(parents=True, exist_ok=True)

        log_dir.mkdir(parents=True, exist_ok=True)

        task_configs = config["tasks"]
        inspections_config = config.get("inspections", {})

        if inspections_config.get("enabled", False):
            inspect_tasks(
                task_configs,
                output_dir / "inspections"
            )

        sync = [output_dir, (checkpoint_lift_dir, checkpoint_core_dir, checkpoint_proj_dir), log_dir, task_configs]

        train_datasets, val_datasets, test_datasets, metadata = loadData(task_configs, seed=seed)
    else:
        sync = [None, None, None, None]

    dist.barrier()  # A barrier to avoid loading from net in subprocesses
    dist.broadcast_object_list(sync, src=0)

    output_dir, (checkpoint_lift_dir, checkpoint_core_dir, checkpoint_proj_dir), log_dir, task_configs = sync

    if global_rank != 0:
        train_datasets, val_datasets, test_datasets, metadata = loadData(task_configs, seed=seed)

    TRAINER_BATCH_SIZE = 1
    VAL_BATCH_SIZE = 1

    train_set = MultiPhysicsDataset(train_datasets)
    val_set = MultiPhysicsDataset(val_datasets)
    test_set = MultiPhysicsDataset(test_datasets)

    train_sampler = DistributedSampler(
        train_set, num_replicas=world_size, rank=global_rank, drop_last=True, seed=sampler_seed
    )
    val_sampler = DistributedSampler(
        val_set, num_replicas=world_size, rank=global_rank, drop_last=True, seed=sampler_seed
    )
    test_sampler = DistributedSampler(
        test_set, num_replicas=world_size, rank=global_rank, drop_last=True, seed=sampler_seed
    )
    train_loader = DataLoader(dataset=train_set, batch_size=TRAINER_BATCH_SIZE, sampler=train_sampler, shuffle=False)
    val_loader = DataLoader(dataset=val_set, batch_size=VAL_BATCH_SIZE, sampler=val_sampler, shuffle=False)
    test_loader = DataLoader(dataset=test_set, sampler=test_sampler, shuffle=False)

    loader_channels = getLoadersChannels(train_loader)
    if global_rank == 0:
        write_run_metadata(output_dir, config_path, config, metadata, loader_channels)

    CORE_IDX = 0

    core_checkpoint = load_from_dir(args.core_checkpoint)[CORE_IDX] if args.core_checkpoint is not None else None
    liftings = load_from_dir(args.lift_checkpoint_dir) if args.lift_checkpoint_dir is not None else None
    projections = load_from_dir(args.proj_checkpoint_dir) if args.proj_checkpoint_dir is not None else None

    model_blocks = build_model(
        loader_channels,
        model_config,
        core_checkpoint,
        liftings,
        projections,
    )

    print(
        f'global_rank: {global_rank}, lengths: {train_set._data_lens}, '
        f'replicas: {train_sampler.num_replicas}, samples: {train_sampler.num_samples}'
    )

    model = Muno(
        liftings=model_blocks[0],
        core=model_blocks[1],
        projections=model_blocks[2],
        rollover_mode='rollout',
    )
    model.to(device=device)

    DEFAULT_MODE = 'pretrain'  # insert selection of the mode from a config
    model.setMode(DEFAULT_MODE)

    model = DistributedDataParallel(
        model,
        device_ids=[local_rank],
        output_device=local_rank,
        find_unused_parameters=True,
    )

    print(f'model.device_ids are {model.device_ids}')

    trainer = Trainer(enforce_channel_sparsity=False)

    trainer.setSampleVisPath(path=output_dir / "vis")

    trainer.gradient_accumulation_steps = int(training_config["gradient_accumulation_steps"])
    print(f"gradient_accumulation_steps: {trainer.gradient_accumulation_steps}")

    trainer.setLogger(filename=str(log_dir / "train.log"))
    if seed is not None:
        trainer._logger.write(
            f"seed {seed} | deterministic {seed_config.get('deterministic', False)}"
        )

    trainer.train_main_fno = training_config.get("train_main_fno", False)
    print(f"train_main_fno: {trainer.train_main_fno}")

    trainer.buildModel(model)
    trainer.to(device)

    trainer.save_paths = (
        [str(checkpoint_lift_dir / f"lift_{idx}.pt") for idx in range(len(model_blocks[0]))],
        str(checkpoint_core_dir / "core.pt"),
        [str(checkpoint_proj_dir / f"proj_{idx}.pt") for idx in range(len(model_blocks[0]))],
    )

    trainer.buildOptimizer(
        n_dim=model_config.get("n_dim", 2),
        params_scheduler=build_scheduler_config(training_config, epochs),
        params_opt=build_optimizer_config(training_config),
        trainer_loss=[GenericLoss(nrmse), GenericLoss(spectral_nrmse)],
    )

    # Fit normalizers across all ranks directly from the un-oversampled per-task train_datasets list
    # and synchronize stats via all-reduce (Chan's parallel variance formula).
    data_processors = build_data_processors(
        train_datasets,
        config=config.get("normalization"),
        device=device,
        seed=sampler_seed,
    )
    if global_rank == 0:
        print(f'build_data_processors result is {type(data_processors)} : {data_processors}')
        save_data_processors(data_processors, output_dir)

    trainer.train(
        train_loader=train_loader,
        val_loader=val_loader,
        train_epochs=epochs,
        data_processor=data_processors,
    )

    dist.barrier()
    if global_rank == 0:
        metrics_config = config.get("metrics", {})
        evaluation_config = config.get("evaluation", {})
        evaluate_after_training = evaluation_config.get("after_training", True)

        if evaluate_after_training and metrics_config:
            val_metrics = evaluate_multitask_loaders(
                trainer=trainer,
                loaders=val_loader,
                data_processors=data_processors,
                task_metadata=metadata,
                metrics_config=metrics_config,
                split_name="val",
            )
            save_metrics(
                val_metrics,
                output_dir=output_dir,
                filename_stem="val_metrics",
            )

            test_metrics = evaluate_multitask_loaders(
                trainer=trainer,
                loaders=test_loader,
                data_processors=data_processors,
                task_metadata=metadata,
                metrics_config=metrics_config,
                split_name="test",
            )
            save_metrics(
                test_metrics,
                output_dir=output_dir,
                filename_stem="test_metrics",
            )

    destroy_process_group()


if __name__ == "__main__":
    main()