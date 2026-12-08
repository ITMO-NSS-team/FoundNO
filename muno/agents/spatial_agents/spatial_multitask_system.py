from collections.abc import Mapping
from pathlib import Path

from torch import nn

from muno.agents.spatial_agents.spatial_system import (
    SpatialAgentSystem,
    TaskOperator,
    clear_grid_cache,
)


class MultiTaskSpatialSystem(nn.Module):
    def __init__(self, core, task_systems, *, train_operator=False):
        super().__init__()
        if not isinstance(core, nn.Module):
            raise TypeError("core must be nn.Module")
        if not isinstance(task_systems, Mapping) or not task_systems:
            raise ValueError("task_systems must be a non-empty mapping")
        if any(not isinstance(name, str) or not name for name in task_systems):
            raise ValueError("Task names must be non-empty strings")

        used_parameters = {id(parameter) for parameter in core.parameters()}
        for name, system in task_systems.items():
            if not isinstance(system, SpatialAgentSystem):
                raise TypeError(f"{name}: expected SpatialAgentSystem")
            if not isinstance(system.operator, TaskOperator):
                raise TypeError(f"{name}: expected TaskOperator")
            if system.operator.core is not None:
                raise ValueError(f"{name}: the task must not own a core")

            parameters = {id(parameter) for parameter in system.parameters()}
            if used_parameters & parameters:
                raise ValueError(f"{name}: only the external core may be shared")
            used_parameters.update(parameters)

        self.core = core
        self.task_names = tuple(task_systems)
        self._task_keys = {
            name: str(index) for index, name in enumerate(self.task_names)
        }
        self.task_systems = nn.ModuleDict({
            self._task_keys[name]: system
            for name, system in task_systems.items()
        })
        clear_grid_cache(self.core)
        self.set_operator_trainable(train_operator)

    @classmethod
    def from_data_agents(
        cls,
        data_agents,
        system_options,
        *,
        train_operator=False,
        device="cpu",
    ):
        if not isinstance(data_agents, Mapping) or not data_agents:
            raise ValueError("data_agents must be a non-empty mapping")
        if set(system_options) != set(data_agents):
            raise ValueError("Provide system_options for every selected task")

        run_dirs = {
            Path(data.run_dir).resolve() for data in data_agents.values()
        }
        if len(run_dirs) != 1:
            raise ValueError("All tasks must use the same original MUNO run")

        for name, options in system_options.items():
            if "train_operator" in options:
                raise ValueError(
                    f"{name}: train_operator must be set for the whole system"
                )

        first_data = next(iter(data_agents.values()))
        core = first_data.load_core()
        task_systems = {}

        for name, data in data_agents.items():
            lifting, projection = data.load_task_transforms()
            operator = TaskOperator(lifting, None, projection)
            task_systems[name] = SpatialAgentSystem(
                operator,
                data.in_channels,
                data.out_channels,
                train_operator=train_operator,
                **system_options[name],
            )

        return cls(
            core,
            task_systems,
            train_operator=train_operator,
        ).to(device)

    def task_system(self, task_name):
        if task_name not in self._task_keys:
            raise KeyError(f"Unknown task: {task_name}")
        return self.task_systems[self._task_keys[task_name]]

    def set_operator_trainable(self, enabled):
        if type(enabled) is not bool:
            raise TypeError("enabled must be bool")
        self._operator_trainable = enabled
        self.core.requires_grad_(enabled)
        self.core.train(self.training and enabled)
        for system in self.task_systems.values():
            system.set_operator_trainable(enabled)
        return self

    def train(self, mode=True):
        super().train(mode)
        if not self._operator_trainable:
            self.core.eval()
        return self

    def _apply(self, fn, recurse=True):
        super()._apply(fn, recurse=recurse)
        clear_grid_cache(self.core)
        return self

    def trainable_parameters(self, mode):
        if mode not in {"global", "local", "learned"}:
            raise ValueError("Training mode must be global, local or learned")

        if mode == "global":
            modules = [
                self.core,
                *(system.operator for system in self.task_systems.values()),
            ]
            parameters = [
                parameter
                for module in modules
                for parameter in module.parameters()
                if parameter.requires_grad
            ]
        else:
            parameters = [
                parameter
                for parameter in self.parameters()
                if parameter.requires_grad
            ]

        if not parameters:
            raise ValueError("No trainable parameters for the selected mode")
        return parameters

    def forward(
        self,
        task_name,
        x,
        *,
        mode="learned",
        rounds=1,
        relaxation=1.0,
        record_history=False,
    ):
        """Return (prediction, spatial details); details are None in global mode."""
        system = self.task_system(task_name)

        if mode == "global":
            if (
                x.ndim not in (4, 5)
                or not x.is_floating_point()
                or x.shape[1] != system.in_channels
            ):
                raise ValueError(f"{task_name}: invalid input")

            prediction = system.predict_operator(x, core=self.core)
            expected = (x.shape[0], system.out_channels, *x.shape[2:])
            if tuple(prediction.shape) != expected:
                raise ValueError(f"{task_name}: invalid prediction shape")
            return prediction, None

        output = system(
            x,
            core=self.core,
            mode=mode,
            rounds=rounds,
            relaxation=relaxation,
            record_history=record_history,
        )
        return output.prediction, output
