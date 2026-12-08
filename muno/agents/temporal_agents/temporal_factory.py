from contextlib import ExitStack, contextmanager
import copy

import torch

from muno.agents.spatial_agents.spatial_experiment import seed_experiment
from muno.agents.spatial_agents.spatial_system import TaskOperator
from muno.agents.temporal_agents.temporal_loading import TemporalDataAgent
from muno.agents.temporal_agents.temporal_multitask_system import MultiTaskTemporalSystem
from muno.agents.temporal_agents.temporal_operator import TemporalOperator
from muno.agents.temporal_agents.temporal_system import TemporalAgentSystem


@contextmanager
def prepare_temporal_system(
    run_dir,
    tasks,
    *,
    train_operator=False,
    device="cpu",
    seed=42,
    file_paths=None,
    normalization_eps=1e-7,
    netcdf_engine="h5netcdf",
):
    """Build one shared core and close data sources on leaving the context."""
    if not isinstance(tasks, dict) or not tasks:
        raise ValueError("tasks must be a nonempty dictionary")
    if any(not isinstance(name, str) or not name for name in tasks):
        raise ValueError("Task names must be nonempty strings")
    if type(train_operator) is not bool:
        raise TypeError("train_operator must be bool")

    seed_experiment(seed)
    device = torch.device(device)

    with ExitStack() as stack:
        data_agents = {}
        task_systems = {}
        model_options = {}

        for name, config in tasks.items():
            if set(config) != {"data", "system"}:
                raise ValueError(f"{name}: expected data and system sections")

            data = stack.enter_context(TemporalDataAgent(
                run_dir,
                name,
                seed=seed,
                file_paths=file_paths,
                normalization_eps=normalization_eps,
                netcdf_engine=netcdf_engine,
                **config["data"],
            ))
            data_agents[name] = data

            options = {
                "overlap_steps": 0,
                "hidden_channels": 16,
                "correction_scale": 1.0,
                "time_reference": "absolute",
                "coordinate_bounds": {},
                **copy.deepcopy(config["system"]),
            }
            allowed = {
                "block_steps", "overlap_steps", "hidden_channels",
                "correction_scale", "time_reference", "coordinate_bounds",
            }
            if set(options) - allowed or "block_steps" not in options:
                raise ValueError(f"{name}: invalid system options")

            example = data.datasets["train"][0]
            initial = example["inputs"]["initial_state"]
            if initial.ndim != 3:
                raise ValueError(f"{name}: expected initial state [C, H, W]")

            grid_shape = tuple(
                len(data.spatial_coordinates[axis]) for axis in ("x", "y")
            )
            if tuple(initial.shape[1:]) != grid_shape:
                raise ValueError(
                    f"{name}: coordinates do not match field shape"
                )

            checkpoint = data.checkpoint
            lifting, projection = checkpoint.load_task_transforms()
            operator = TemporalOperator(
                TaskOperator(lifting, None, projection),
                data.adapter_config,
                state_channels=initial.shape[0],
                in_channels=checkpoint.in_channels,
                out_channels=checkpoint.out_channels,
                block_steps=options["block_steps"],
                time_step=data.time_step,
                input_normalizer=checkpoint.input_normalizer,
                output_normalizer=checkpoint.output_normalizer,
                spatial_coordinates=data.spatial_coordinates,
                coordinate_bounds=options["coordinate_bounds"],
                time_reference=options["time_reference"],
                train_operator=train_operator,
            )

            block_times = (
                example["inputs"]["times"][0]
                + torch.arange(
                    operator.block_steps + 1, dtype=torch.float64
                ) * data.time_step
            )
            with torch.no_grad():
                inputs = operator.build_input(
                    initial.unsqueeze(0),
                    block_times,
                    static_fields={
                        key: value.unsqueeze(0)
                        for key, value
                        in example["inputs"]["static_fields"].items()
                    },
                    constants=example["inputs"]["constants"],
                )
                if not torch.isfinite(inputs).all():
                    raise ValueError(f"{name}: nonfinite operator inputs")

            del inputs, example, initial

            task_systems[name] = TemporalAgentSystem(
                operator,
                overlap_steps=options["overlap_steps"],
                hidden_channels=options["hidden_channels"],
                correction_scale=options["correction_scale"],
            )
            model_options[name] = options

        first = next(iter(data_agents.values()))
        model = MultiTaskTemporalSystem(
            first.checkpoint.load_core(),
            task_systems,
            train_operator=train_operator,
        ).to(device).eval()

        manifest = {
            "checkpoint_run": str(first.checkpoint.run_dir),
            "task_names": list(data_agents),
            "train_operator": train_operator,
            "seed": seed,
            "system_options": model_options,
            "data": {
                name: data.manifest for name, data in data_agents.items()
            },
        }
        yield model, data_agents, manifest
