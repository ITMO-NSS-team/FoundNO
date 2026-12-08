from collections.abc import Mapping

from torch import nn

from muno.agents.spatial_agents.spatial_system import TaskOperator, clear_grid_cache
from muno.agents.temporal_agents.temporal_system import TemporalAgentSystem


class MultiTaskTemporalSystem(nn.Module):
    """One shared core with task-specific temporal systems."""

    def __init__(self, core, task_systems, *, train_operator=False):
        super().__init__()
        if not isinstance(core, nn.Module):
            raise TypeError("core must be nn.Module")
        if not isinstance(task_systems, Mapping) or not task_systems:
            raise ValueError("task_systems must be a nonempty mapping")
        if any(not isinstance(name, str) or not name for name in task_systems):
            raise ValueError("Task names must be nonempty strings")

        used_tensors = {
            id(value) for value in (*core.parameters(), *core.buffers())
        }
        for name, system in task_systems.items():
            if not isinstance(system, TemporalAgentSystem):
                raise TypeError(f"{name}: expected TemporalAgentSystem")

            operator = system.operator.operator
            if not isinstance(operator, TaskOperator):
                raise TypeError(
                    f"{name}: expected a TaskOperator inside TemporalOperator"
                )
            if operator.core is not None:
                raise ValueError(
                    f"{name}: task operator must receive its core externally"
                )

            tensors = {
                id(value)
                for value in (*system.parameters(), *system.buffers())
            }
            if used_tensors & tensors:
                raise ValueError(
                    f"{name}: task parameters and buffers must not be shared; "
                    "only the external core is common"
                )
            used_tensors.update(tensors)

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

    def task_system(self, task_name):
        if task_name not in self._task_keys:
            raise KeyError(f"Unknown temporal task: {task_name}")
        return self.task_systems[self._task_keys[task_name]]

    def set_operator_trainable(self, enabled):
        if type(enabled) is not bool:
            raise TypeError("train_operator must be bool")

        self._operator_trainable = enabled
        self.core.requires_grad_(enabled)
        self.core.train(self.training and enabled)

        for system in self.task_systems.values():
            system.operator.set_operator_trainable(enabled)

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

    def trainable_parameters(self, *, apply_correction=True):
        if type(apply_correction) is not bool:
            raise TypeError("apply_correction must be bool")

        modules = [self.core]
        for system in self.task_systems.values():
            modules.append(system.operator)
            if apply_correction:
                modules.append(system.corrector)

        parameters = list({
            id(parameter): parameter
            for module in modules
            for parameter in module.parameters()
            if parameter.requires_grad
        }.values())

        if not parameters:
            raise ValueError("No trainable parameters for the selected experiment")

        return parameters

    def forward(
        self,
        task_name,
        initial_state,
        times,
        *,
        static_fields=None,
        constants=None,
        mode="overlap_messages",
        rounds=1,
        apply_correction=True,
        detach_every=None,
    ):
        system = self.task_system(task_name)
        return system(
            initial_state,
            times,
            static_fields=static_fields,
            constants=constants,
            mode=mode,
            rounds=rounds,
            apply_correction=apply_correction,
            detach_every=detach_every,
            core=self.core,
        )
