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


def _coordinate_vector(values, axis):
    values = np.asarray(values)
    if (
        values.ndim != 1
        or values.size == 0
        or values.dtype.kind not in "iuf"
    ):
        raise ValueError(f"Coordinate {axis} must be a nonempty real vector")

    values = values.astype(np.float64, copy=True)
    if not np.isfinite(values).all():
        raise ValueError(f"Coordinate {axis} must be finite")

    differences = np.diff(values)
    if not (np.all(differences > 0) or np.all(differences < 0)):
        raise ValueError(f"Coordinate {axis} must be strictly monotonic")

    return values


def read_spatial_coordinates(
    source,
    index,
    *,
    data_order,
    coordinate_paths=None,
    coordinate_values=None,
    component=None,
):
    """Read rectilinear coordinates after the source's spatial selection."""
    if type(index) is not int or not 0 <= index < len(source):
        raise IndexError("Expected a valid nonnegative source index")

    paths = {} if coordinate_paths is None else dict(coordinate_paths)
    explicit = {} if coordinate_values is None else dict(coordinate_values)

    if (set(paths) | set(explicit)) - {"x", "y", "z"}:
        raise ValueError("Coordinate keys must be x, y or z")
    if set(paths) & set(explicit):
        raise ValueError("Specify a path or explicit values for each coordinate")

    options = dict(
        data_order=data_order,
        coordinate_paths=paths,
        coordinate_values=explicit,
        component=component,
    )

    if isinstance(source, ConcatSource):
        source._build_index()
        child = bisect_right(source._offsets, index) - 1
        return read_spatial_coordinates(
            source.sources[child],
            index - source._offsets[child],
            **options,
        )

    if isinstance(source, MultiNetCDFSource):
        if component not in source.components:
            raise ValueError("Specify the physical field component")
        options["component"] = None
        return read_spatial_coordinates(
            source.components[component], index, **options
        )

    order = data_order.upper()
    if (
        len(set(order)) != len(order)
        or any(axis not in "TCXYZHW" for axis in order)
    ):
        raise ValueError("Invalid data_order")

    labels = [
        axis for axis in ("X", "Y", "Z", "H", "W")
        if axis in order
    ]
    if not 1 <= len(labels) <= 3:
        raise ValueError("Expected one, two or three spatial dimensions")

    axes = tuple("xyz"[:len(labels)])
    if (set(paths) | set(explicit)) - set(axes):
        raise ValueError("Coordinate configuration contains an absent spatial axis")

    group = None
    default_paths = {}

    if isinstance(source, NetCDFSource):
        source._open()
        dimensions = tuple(
            dim for dim in source._array.dims if dim != source.sample_dim
        )
        shape = tuple(source._array.sizes[dim] for dim in dimensions)
        positions = {
            axis: order.index(label)
            for axis, label in zip(axes, labels)
        }

    elif isinstance(source, HDF5GroupSource):
        source._ensure_sample_keys()
        group = source._open()[source._sample_keys[index]]
        field_path = (
            next(iter(source.variables.values()))
            if source.variables is not None else source.variable_path
        )
        shape = group[field_path].shape
        positions = {
            axis: order.index(label)
            for axis, label in zip(axes, labels)
        }
        default_paths = {axis: f"grid/{axis}" for axis in axes}

    elif isinstance(source, TheWellHDF5Source):
        group = source._open()
        if (
            int(group.attrs["n_spatial_dims"]) != len(labels)
            or order != "TC" + "".join(labels)
        ):
            raise ValueError(
                "The Well data_order must describe its T,C,spatial output"
            )

        fields = source._get_field_groups(group)
        field_paths = [
            f"{name}/{field}"
            for name in ("t0_fields", "t1_fields", "t2_fields")
            for field in fields.get(name, [])
        ]
        if not field_paths:
            raise ValueError("No The Well fields selected")

        field_shape = group[field_paths[0]].shape
        shape = tuple(
            size for position, size in enumerate(field_shape)
            if position != source.sample_dim
        )

        # The Well applies selection before inserting the channel dimension.
        positions = {
            axis: offset + 1
            for offset, axis in enumerate(axes)
        }
        default_paths = {
            axis: f"dimensions/{axis}" for axis in axes
        }

    elif isinstance(source, HDF5Source):
        group = source._open()
        field_shape = source._get_length_dataset().shape
        shape = tuple(
            size for position, size in enumerate(field_shape)
            if position != source.sample_dim
        )
        positions = {
            axis: order.index(label)
            for axis, label in zip(axes, labels)
        }

    else:
        raise TypeError(
            f"Coordinate reading is not implemented for {type(source).__name__}"
        )

    if not isinstance(source, TheWellHDF5Source) and len(shape) != len(order):
        raise ValueError("data_order does not match the source sample dimensions")

    result = {}
    for axis in axes:
        position = positions[axis]
        raw_length = shape[position]

        if axis in explicit:
            values = explicit[axis]

        elif isinstance(source, NetCDFSource):
            dimension = dimensions[position]
            name = paths.get(axis, dimension)
            if name not in source._ds.variables:
                raise ValueError(
                    f"No physical coordinate '{name}' in {source.path}; "
                    "provide documented coordinate_values"
                )

            coordinate = source._ds[name]
            if source.sample_dim in coordinate.dims:
                coordinate = coordinate.isel({source.sample_dim: index})
            if coordinate.dims != (dimension,):
                raise ValueError(
                    f"Coordinate {axis} must match its field dimension"
                )
            values = coordinate.to_numpy()

        else:
            name = paths.get(axis, default_paths.get(axis))
            if name is None or name not in group:
                raise ValueError(
                    f"Physical coordinate {axis} not found; specify its path"
                )

            coordinate = group[name]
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
                raise ValueError(
                    f"Unsupported coordinate layout for {axis}"
                )

        values = _coordinate_vector(values, axis)
        if values.size != raw_length:
            raise ValueError(
                f"Coordinate {axis}: expected {raw_length} original points, "
                f"got {values.size}"
            )

        selector = source.axis_selection.get(position, slice(None))
        result[axis] = _coordinate_vector(values[selector], axis)

    return result
