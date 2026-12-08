import argparse
import csv
import hashlib
import json
import platform
import re
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import torch
import yaml
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from muno.agents.spatial_agents.spatial_data import SpatialDataAgent
from muno.agents.spatial_agents.spatial_experiment import run_comparison


def write_json(path, value):
    with path.open("w", encoding="utf-8") as handle:
        json.dump(
            value,
            handle,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )


def write_csv(path, rows):
    columns = list(
        dict.fromkeys(key for row in rows for key in row)
    )

    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def result_tables(report):
    summary = []
    errors = []
    history = []

    for name, metrics in report["results"].items():
        row = {"variant": name}

        row.update({
            key: value
            for key, value in metrics.items()
            if not isinstance(value, (list, dict))
        })

        for key in (
            "rmse_per_channel",
            "relative_l2_per_channel",
        ):
            for channel, value in enumerate(metrics[key]):
                row[f"{key}_{channel}"] = value

        summary.append(row)

        for channel, values in enumerate(
            metrics["rmse_per_channel_time"]
        ):
            for offset, value in enumerate(values):
                errors.append({
                    "variant": name,
                    "channel": channel,
                    "target_time_index": (
                        metrics["time_start"] + offset
                    ),
                    "rmse": value,
                })

    for name, fitted in report["training"].items():
        for row in fitted["history"]:
            history.append({"variant": name, **row})

    return summary, errors, history


def new_figure(
    *,
    rows=1,
    columns=1,
    figsize=(9, 5),
):
    figure = Figure(
        figsize=figsize,
        constrained_layout=True,
    )
    FigureCanvasAgg(figure)

    axes = figure.subplots(
        rows,
        columns,
        squeeze=False,
    )

    return figure, axes


def make_training_figure(training):
    figure, axes = new_figure(
        rows=len(training),
        figsize=(10, 3.5 * len(training)),
    )
    for axis, (name, fitted) in zip(axes[:, 0], training.items()):
        history = fitted["history"]
        axis.plot(
            [row["epoch"] for row in history],
            [row["validation_mse"] for row in history],
            label="validation",
        )
        trained = [row for row in history if row["train_mse"] is not None]
        if trained:
            axis.plot(
                [row["epoch"] for row in trained],
                [row["train_mse"] for row in trained],
                label="train",
            )
        axis.axvline(fitted["best_epoch"], color="black", linestyle="--")
        axis.set_title(name)
        axis.set_xlabel("Epoch")
        axis.set_ylabel("Normalized MSE")
        axis.grid(alpha=0.25)
        axis.legend()
    return figure


def make_figures(
    report,
    *,
    channel_names=None,
    time_index=-1,
):
    if type(time_index) is not int:
        raise ValueError("time_index must be an integer")

    results = report["results"]
    examples = report["examples"]
    names = list(results)
    reference = examples[names[0]]["target"]

    channels = reference.shape[1]
    labels = channel_names or [
        f"channel_{i}" for i in range(channels)
    ]

    if len(labels) != channels:
        raise ValueError(
            "channel_names must match the output channels"
        )

    times = reference.shape[2] if reference.ndim == 5 else 1
    selected_time = (
        time_index
        if time_index >= 0
        else times + time_index
    )

    if not 0 <= selected_time < times:
        raise ValueError(
            "Plot time_index is outside the target trajectory"
        )

    for name in names:
        example = examples[name]

        if not torch.equal(example["target"], reference):
            raise ValueError(
                "Field plots must compare the same target example"
            )

        for key in (
            "source_index",
            "sample_index",
            "window_start",
        ):
            if example.get(key) != examples[names[0]].get(key):
                raise ValueError(
                    "Field plots have different sample identifiers"
                )

    figures = {}

    figure, axes = new_figure(figsize=(10, 5))
    axis = axes[0, 0]

    axis.barh(
        names,
        [results[name]["normalized_mse"] for name in names],
    )
    axis.invert_yaxis()
    axis.set_xlabel("Normalized MSE")
    split = report["settings"].get("evaluation_split", "test")
    axis.set_title(f"{split.capitalize()} set")
    axis.grid(axis="x", alpha=0.25)

    figures["comparison"] = figure

    if report["training"]:
        figures["training"] = make_training_figure(report["training"])

    figure, axes = new_figure(
        rows=channels,
        figsize=(10, 3.5 * channels),
    )

    for channel, axis in enumerate(axes[:, 0]):
        for name, metrics in results.items():
            values = metrics["rmse_per_channel_time"][channel]
            indices = (
                np.arange(len(values))
                + metrics["time_start"]
            )

            axis.plot(
                indices,
                values,
                marker=".",
                label=name,
            )

        axis.set_title(labels[channel])
        axis.set_xlabel(
            "Target time index after source selection"
        )
        axis.set_ylabel("RMSE")
        axis.grid(alpha=0.25)

    axes[0, 0].legend(fontsize=8)
    figures["time_errors"] = figure

    def field(tensor, channel):
        array = (
            tensor[0, channel]
            .detach()
            .cpu()
            .numpy()
        )

        return (
            array[selected_time]
            if tensor.ndim == 5
            else array
        )

    grid = report["settings"]["system"].get(
        "grid",
        (2, 2),
    )
    height, width = reference.shape[-2:]

    for channel in range(channels):
        truth = field(reference, channel)

        predictions = [
            field(examples[name]["prediction"], channel)
            for name in names
        ]

        lower = min(
            float(array.min())
            for array in [truth, *predictions]
        )
        upper = max(
            float(array.max())
            for array in [truth, *predictions]
        )

        if lower == upper:
            upper = lower + max(abs(lower), 1.0) * 1e-6

        error_limit = max(
            float(np.abs(prediction - truth).max())
            for prediction in predictions
        )
        error_limit = max(
            error_limit,
            np.finfo(np.float32).eps,
        )

        figure, axes = new_figure(
            rows=len(names),
            columns=3,
            figsize=(12, 2.5 * len(names)),
        )

        for row, (name, prediction) in enumerate(
            zip(names, predictions)
        ):
            arrays = (
                truth,
                prediction,
                np.abs(prediction - truth),
            )

            for column, array in enumerate(arrays):
                axis = axes[row, column]
                error_panel = column == 2

                image = axis.imshow(
                    array,
                    origin="lower",
                    cmap="magma" if error_panel else "viridis",
                    vmin=0 if error_panel else lower,
                    vmax=error_limit if error_panel else upper,
                )

                for boundary in range(1, grid[0]):
                    axis.axhline(
                        boundary * height // grid[0] - 0.5,
                        color="white",
                        linestyle="--",
                        linewidth=0.6,
                    )

                for boundary in range(1, grid[1]):
                    axis.axvline(
                        boundary * width // grid[1] - 0.5,
                        color="white",
                        linestyle="--",
                        linewidth=0.6,
                    )

                if row == 0:
                    axis.set_title(
                        ("Target", "Prediction", "Absolute error")[column]
                    )

                if column == 0:
                    axis.set_ylabel(
                        f"{name}\nGrid axis 0",
                        fontsize=8,
                    )

                if row == len(names) - 1:
                    axis.set_xlabel("Grid axis 1")

                figure.colorbar(
                    image,
                    ax=axis,
                    shrink=0.8,
                )

        source = examples[names[0]].get(
            "source_index",
            "unknown",
        )

        figure.suptitle(
            f"{labels[channel]} | target index {selected_time}"
            f" | source {source}"
        )

        figures[f"field_channel_{channel}"] = figure

    return figures


def save_report(report, directory, plots):
    summary = {
        key: value
        for key, value in report.items()
        if key not in {"checkpoints", "examples"}
    }

    write_json(
        directory / "results.json",
        summary,
    )

    rows, errors, history = result_tables(report)

    write_csv(directory / "comparison.csv", rows)
    write_csv(directory / "time_errors.csv", errors)
    write_csv(directory / "training.csv", history)

    for name, state in report["checkpoints"].items():
        torch.save(
            state,
            directory / f"{name}.pt",
        )

    torch.save(
        report["examples"],
        directory / "examples.pt",
    )

    figures = make_figures(report, **plots)

    try:
        for name, figure in figures.items():
            figure.savefig(
                directory / f"{name}.png",
                dpi=140,
            )
    finally:
        for figure in figures.values():
            figure.clear()


def environment_info(device):
    packages = {}

    for name in (
        "torch",
        "numpy",
        "neuraloperator",
        "xarray",
        "h5netcdf",
        "matplotlib",
    ):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None

    import muno.agents.spatial_agents.spatial_experiment as experiment_module

    source_dir = Path(experiment_module.__file__).parent
    paths = [
        *source_dir.glob("spatial_*.py"),
        Path(__file__),
    ]

    hashes = {
        str(path.resolve()): hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
        for path in paths
    }

    device = torch.device(device)

    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": packages,
        "torch_cuda": torch.version.cuda,
        "device": str(device),
        "gpu": (
            torch.cuda.get_device_name(device)
            if device.type == "cuda"
            else None
        ),
        "deterministic_algorithms": (
            torch.are_deterministic_algorithms_enabled()
        ),
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "code_sha256": hashes,
    }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--run-name",
        default="spatial_poseidon",
    )
    parser.add_argument("--device")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--smoke", action="store_true")

    args = parser.parse_args()

    if not re.fullmatch(
        r"[A-Za-z0-9][A-Za-z0-9_-]*",
        args.run_name,
    ):
        raise ValueError(
            "run-name may contain letters, digits, "
            "underscores and hyphens"
        )

    with args.config.open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)

    if not isinstance(config, dict):
        raise ValueError("The config must be a mapping")

    allowed = {
        "data",
        "experiment",
        "output_dir",
        "plots",
    }

    if (
        set(config) - allowed
        or not {"data", "experiment", "output_dir"} <= set(config)
    ):
        raise ValueError(
            f"Expected config sections: {sorted(allowed)}"
        )

    experiment = config["experiment"]

    if args.device is not None:
        experiment["device"] = args.device

    if args.smoke:
        experiment["training_options"]["epochs"] = 1
        experiment["loader_options"]["limits"] = {
            "train": 2,
            "val": 1,
            "test": 1,
        }

    if args.epochs is not None:
        if args.epochs < 0:
            raise ValueError("epochs must be non-negative")

        experiment["training_options"]["epochs"] = args.epochs

    device = experiment.get("device", "cpu")

    if (
        torch.device(device).type == "cuda"
        and not torch.cuda.is_available()
    ):
        raise RuntimeError(
            "CUDA is unavailable; use --device cpu"
        )

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")

    directory = (
        Path(config["output_dir"])
        .expanduser()
        .resolve()
    )
    directory = directory / f"{args.run_name}_{timestamp}"
    directory.mkdir(parents=True, exist_ok=False)

    with (directory / "config.yaml").open(
        "w",
        encoding="utf-8",
    ) as handle:
        yaml.safe_dump(
            config,
            handle,
            allow_unicode=True,
            sort_keys=False,
        )

    write_json(
        directory / "environment.json",
        environment_info(device),
    )
    write_json(
        directory / "status.json",
        {"status": "running"},
    )

    data = None

    try:
        data = SpatialDataAgent(**config["data"])

        report = run_comparison(
            data,
            **experiment,
        )

        save_report(
            report,
            directory,
            config.get("plots", {}),
        )

        write_json(
            directory / "status.json",
            {"status": "complete"},
        )

    except Exception as error:
        write_json(
            directory / "status.json",
            {
                "status": "failed",
                "error": (
                    f"{type(error).__name__}: {error}"
                ),
            },
        )
        raise

    finally:
        if data is not None:
            data.close()

    print(f"Results: {directory}")


if __name__ == "__main__":
    main()
