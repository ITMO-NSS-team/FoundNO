from bisect import bisect_right

import numpy as np

from muno.data.benchmarks.sources import (
    ConcatSource,
    HDF5GroupSource,
    HDF5Source,
    MultiNetCDFSource,
    NetCDFSource,
    TheWellHDF5Source,
)


def validate_times(values):
    times = np.asarray(values)
    if times.ndim != 1 or times.size < 2:
        raise ValueError("Time coordinates must be a vector of at least two values")
    if times.dtype.kind not in "iuf":
        raise TypeError("Time coordinates must be real numbers in physical units")

    times = times.astype(np.float64, copy=True)
    if not np.isfinite(times).all():
        raise ValueError("Time coordinates must be finite")
    if not np.all(np.diff(times) > 0):
        raise ValueError("Time coordinates must be strictly increasing")

    return times


def uniform_time_step(values, *, rtol=1e-4, atol=1e-8):
    times = validate_times(values)
    steps = np.diff(times)
    step = float(np.median(steps))

    if not np.allclose(steps, step, rtol=rtol, atol=atol):
        raise ValueError(
            "Uniform time steps are required; "
            f"observed min={steps.min():.9g}, max={steps.max():.9g}"
        )

    return step


def read_source_times(
    source,
    index,
    *,
    time_axis=0,
    coordinate_path=None,
    time_values=None,
    component=None,
):
    """Read physical times after source selection, before adapter selection."""
    if type(index) is not int or not 0 <= index < len(source):
        raise IndexError("Expected a valid nonnegative source index")
    if type(time_axis) is not int or time_axis < 0:
        raise ValueError("time_axis must be a nonnegative integer")
    if coordinate_path is not None and time_values is not None:
        raise ValueError("Specify coordinate_path or time_values, not both")

    options = dict(
        time_axis=time_axis,
        coordinate_path=coordinate_path,
        time_values=time_values,
        component=component,
    )

    if isinstance(source, ConcatSource):
        source._build_index()
        child = bisect_right(source._offsets, index) - 1
        return read_source_times(
            source.sources[child],
            index - source._offsets[child],
            **options,
        )

    if isinstance(source, MultiNetCDFSource):
        if component not in source.components:
            raise ValueError("Specify the physical field component for time reading")
        options["component"] = None
        return read_source_times(source.components[component], index, **options)

    if isinstance(source, NetCDFSource):
        source._open()
        dimensions = tuple(
            dim for dim in source._array.dims if dim != source.sample_dim
        )
        if time_axis >= len(dimensions):
            raise ValueError("time_axis is outside the source sample dimensions")

        time_dim = dimensions[time_axis]
        raw_length = source._array.sizes[time_dim]

        if time_values is None:
            name = coordinate_path or time_dim
            if name not in source._ds.variables:
                raise ValueError(
                    f"No physical time coordinate '{name}' in {source.path}. "
                    "Provide documented time_values for the original frames."
                )

            coordinate = source._ds[name]
            if source.sample_dim in coordinate.dims:
                coordinate = coordinate.isel({source.sample_dim: index})
            if coordinate.dims != (time_dim,):
                raise ValueError("Time coordinate must match the field time dimension")

            values = coordinate.to_numpy()
        else:
            values = time_values

    elif isinstance(source, (HDF5GroupSource, HDF5Source, TheWellHDF5Source)):
        file = source._open()

        if isinstance(source, HDF5GroupSource):
            source._ensure_sample_keys()
            group = file[source._sample_keys[index]]
            field_path = (
                next(iter(source.variables.values()))
                if source.variables is not None
                else source.variable_path
            )
            shape = group[field_path].shape
            coordinate_name = coordinate_path or "grid/t"
            coordinate_group = group

        elif isinstance(source, TheWellHDF5Source):
            if time_axis != 0:
                raise ValueError("The Well source uses time_axis=0")

            groups = source._get_field_groups(file)
            paths = [
                f"{group}/{name}"
                for group in ("t0_fields", "t1_fields", "t2_fields")
                for name in groups.get(group, [])
            ]
            if not paths:
                raise ValueError("No physical fields selected")

            field_shape = file[paths[0]].shape
            shape = tuple(
                size for axis, size in enumerate(field_shape)
                if axis != source.sample_dim
            )
            coordinate_name = coordinate_path or "dimensions/time"
            coordinate_group = file

        else:
            field_shape = source._get_length_dataset().shape
            shape = tuple(
                size for axis, size in enumerate(field_shape)
                if axis != source.sample_dim
            )
            coordinate_name = coordinate_path
            coordinate_group = file

        if time_axis >= len(shape):
            raise ValueError("time_axis is outside the source sample dimensions")
        raw_length = shape[time_axis]

        if time_values is not None:
            values = time_values
        else:
            if coordinate_name is None or coordinate_name not in coordinate_group:
                raise ValueError("Physical time dataset not found; specify its path")

            coordinate = coordinate_group[coordinate_name]
            if coordinate.ndim == 1:
                values = coordinate[:]
            elif (
                isinstance(source, TheWellHDF5Source)
                and coordinate.ndim == 2
                and bool(coordinate.attrs.get("sample_varying", False))
                and coordinate.shape[0] == len(source)
            ):
                values = coordinate[index, :]
            else:
                raise ValueError("Unsupported time coordinate layout")

    else:
        raise TypeError(
            f"Time reading is not implemented for {type(source).__name__}"
        )

    times = validate_times(values)
    if times.size != raw_length:
        raise ValueError(
            f"Expected {raw_length} original time coordinates, got {times.size}"
        )

    selector = source.axis_selection.get(time_axis, slice(None))
    return validate_times(times[selector])
