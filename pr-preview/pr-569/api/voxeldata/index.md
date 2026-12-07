# VoxelData geometry (`.vd`)

Spatial geometry is implemented by the standalone [`voxeldata`](<https://github.com/confusius-tools/voxeldata>) package, which ConfUSIus installs. Use the flat `.vd` accessor, available on every DataArray once `confusius` is imported. ConfUSIus does not re-export the module-level functions below: import them from `voxeldata`.

```python
data.vd.voxel_to_world      # (4, 4) affine, or a stack for per-pose geometry.
data.vd.spacing             # {"k": ..., "j": ..., "i": ...}
moved = data.vd.translate([0.0, 0.0, 1.0])
```

See [The VoxelData Model](<https://confusius.tools/pr-preview/pr-569/user-guide/voxeldata/index.md>) for the concepts, and [Signal extraction](<https://confusius.tools/pr-preview/pr-569/api/extract/index.md>) for masks and label maps.

## VoxelDataAccessor

VoxelData operations exposed as `data.vd.<name>`.

Parameters:

- ### **`data`**

  (`DataArray`) –

  DataArray wrapped by xarray when the accessor is resolved.

Methods:

- **`apply`** –

  Apply a world-space affine to the world coordinates.
- **`assign_geometry_coords`** –

  Relabel geometry dimensions, keeping every grid at its position.
- **`canonicalize`** –

  Return a canonical, validated VoxelData array.
- **`convert_world_units`** –

  Express the geometry in another length unit, keeping physical positions.
- **`extract_with_labels`** –

  Aggregate samples by integer regions or overlapping mask layers.
- **`extract_with_mask`** –

  Flatten selected mask samples into a `space` dimension.
- **`flip`** –

  Reflect world geometry without reversing the voxel array.
- **`get_relative_transform`** –

  Return the transform mapping this world space into `other`'s.
- **`reindex_voxels`** –

  Rebase voxel coordinates to dense positions.
- **`reindex_voxels_like`** –

  Rebase voxel coordinates onto `reference`'s voxel labels.
- **`remove_transform`** –

  Remove the transform to the space called `name`.
- **`rotate`** –

  Rotate world geometry without resampling.
- **`set_transform`** –

  Store the transform from world space to the space called `name`.
- **`set_voxel_to_world`** –

  Attach a new voxel-to-world affine.
- **`set_world_units`** –

  Relabel the world coordinate unit without rescaling the geometry.
- **`translate`** –

  Translate world geometry without resampling.
- **`unmask`** –

  Reconstruct the full mask grid from positional `space` samples.
- **`validate`** –

  Validate that this DataArray follows the VoxelData model.
- **`zoom`** –

  Rescale world geometry without resampling.

Attributes:

- **`bounding_box`** (`dict[str, tuple[float, float]]`) –

  World-space bounding box enclosing every voxel across all grids.
- **`direction`** (`ndarray`) –

  World-space direction matrix.
- **`dt`** (`float | None`) –

  Sampling interval of a shared time coordinate.
- **`geometry_center`** (`dict[str, float]`) –

  Midpoint of the world-space bounding box enclosing all grids.
- **`geometry_dims`** (`tuple[str, ...]`) –

  Named affine dependencies, in affine batch-axis order.
- **`index`** (`VoxelToWorldIndex`) –

  Attached voxel-to-world index.
- **`is_axis_aligned`** (`bool`) –

  Whether the voxel-to-world affine is axis-aligned.
- **`origin`** (`dict[str, float]`) –

  World position of the first sampled voxel.
- **`spacing`** (`dict[str, float | None]`) –

  Physical sample spacing along native voxel axes only.
- **`transforms`** (`dict[str, ndarray]`) –

  Space transforms stored on the index, keyed by target space name.
- **`voxel_to_world`** (`ndarray`) –

  Voxel-to-world affine.
- **`world_units`** (`str`) –

  Physical unit of the world coordinates.

### bounding\_box

```python
bounding_box: dict[str, tuple[float, float]]
```

World-space bounding box enclosing every voxel across all grids.

Returns:

- `dict[str, tuple[float, float]]` –

  World axis names mapped to `(min, max)` bounds in `.vd.world_units`. Select geometry dependencies first for grid-specific bounds.

### direction

```python
direction: ndarray
```

World-space direction matrix.

Returns:

- `(3, 3) numpy.ndarray` –

  Unit world direction of each voxel axis; identity for axis-aligned data.

### dt

```python
dt: float | None
```

Sampling interval of a shared time coordinate.

Returns:

- `float or None` –

  Median time interval in the time coordinate's units, normally seconds. Sampling is uniform when every interval differs from the median by at most 1%. Irregular sampling or fewer than two timestamps returns `None`. Signal data is not evaluated.

Raises:

- `ValueError` –

  If geometry or the time coordinate is missing, additional timestamp dependencies remain unselected, or timestamps are not finite, real, and strictly increasing.

### geometry\_center

```python
geometry_center: dict[str, float]
```

Midpoint of the world-space bounding box enclosing all grids.

Returns:

- `dict[str, float]` –

  Shared center keyed by world axis name, in `.vd.world_units`. Select geometry dependencies first for a grid-specific center.

### geometry\_dims

```python
geometry_dims: tuple[str, ...]
```

Named affine dependencies, in affine batch-axis order.

Returns:

- `tuple[str, ...]` –

  Geometry-dependent nonspatial dimension names.

### index

```python
index: VoxelToWorldIndex
```

Attached voxel-to-world index.

Returns:

- `VoxelToWorldIndex` –

  The DataArray's voxel-to-world index.

Raises:

- `ValueError` –

  If the DataArray carries no voxel-to-world index.

### is\_axis\_aligned

```python
is_axis_aligned: bool
```

Whether the voxel-to-world affine is axis-aligned.

Returns:

- `bool` –

  Whether world axes align with voxel axes (allowing signed scaling).

### origin

```python
origin: dict[str, float]
```

World position of the first sampled voxel.

Returns:

- `dict[str, float]` –

  Spatial origin keyed by `z`, `y`, `x`, in `.vd.world_units`. Retained voxel labels account for cropping and striding.

Raises:

- `ValueError` –

  If geometry is missing or geometry dependencies remain unselected.

### spacing

```python
spacing: dict[str, float | None]
```

Physical sample spacing along native voxel axes only.

Returns:

- `dict[str, float or None]` –

  World-space step lengths keyed by active voxel dimensions `k`, `j`, `i`. Irregular voxel labels have undefined spacing (`None`). Time sampling is exposed separately through `.vd.dt`.

Raises:

- `ValueError` –

  If geometry is missing or spatial scalings differ across geometries.

### transforms

```python
transforms: dict[str, ndarray]
```

Space transforms stored on the index, keyed by target space name.

Each entry maps world space to the space named by its key: `"brain"` maps world coordinates to brain space. Keys therefore carry no `world_to_` prefix. Transforms are affine for now.

Returns:

- `dict[str, ndarray]` –

  Copy of the transforms: shared `(4, 4)` matrices or stacks in `geometry_dims` order, with both sides expressed in `world_units`. Use `set_transform` and `remove_transform` to update the index; changing the returned dictionary or its matrices has no effect on it.

### voxel\_to\_world

```python
voxel_to_world: ndarray
```

Voxel-to-world affine.

Returns:

- `(4, 4) numpy.ndarray or (*geometry_shape, 4, 4) numpy.ndarray` –

  Affine mapping active voxel dimensions to world coordinates, shared or stacked along `geometry_dims`.

### world\_units

```python
world_units: str
```

Physical unit of the world coordinates.

Returns:

- `str` –

  World coordinate unit.

### apply

```python
apply(
    affine: Any,
    *,
    geometry_dims: tuple[str, ...] | None = None,
    inplace: bool = False,
) -> DataArray
```

Apply a world-space affine to the world coordinates.

Parameters:

- #### **`affine`**

  (`(4, 4) numpy.ndarray or str`) –

  World-space affine, or the target space name of a stored transform. Applying a stored transform makes its space the world space: that transform becomes the identity and every other one is re-expressed.
- #### **`geometry_dims`**

  (`tuple[str, ...]`, default: `None` ) –

  Ordered dependencies of a NumPy action. Defaults to the existing geometry dimensions for a stack, or `()` for a shared affine. Stored transforms already carry their dependencies. New action dependencies are broadcast by name and added to the geometry.
- #### **`inplace`**

  (`bool`, default: `False` ) –

  Whether to modify the DataArray in-place, requiring all native voxel dims.

Returns:

- `DataArray` –

  DataArray with updated world coordinates and space transforms. Scalar-selected voxel dims are restored unless modifying in place.

### assign\_geometry\_coords

```python
assign_geometry_coords(
    coords: Mapping[str, Any] | None = None,
    *,
    inplace: bool = False,
    **coords_kwargs: Any,
) -> DataArray
```

Relabel geometry dimensions, keeping every grid at its position.

Xarray's `assign_coords` cannot tell the index that labels changed, so relabelling a geometry dimension through it invalidates the array. This assigns the labels and rebuilds the index with them. Data, affines, and space transforms keep their order; use `.isel()`/`.sel()` to reorder.

Parameters:

- #### **`coords`**

  (`mapping[str, Any]`, default: `None` ) –

  New labels keyed by geometry dimension, as accepted by `DataArray.assign_coords`.
- #### **`inplace`**

  (`bool`, default: `False` ) –

  Whether to modify the DataArray in-place, requiring all native voxel dims.
- #### **`**coords_kwargs`**

  (`Any`, default: `{}` ) –

  Keyword form of `coords`.

Returns:

- `DataArray` –

  DataArray whose geometry dimensions carry the new labels.

Raises:

- `ValueError` –

  If a key is not a geometry dimension, or the DataArray has no voxel-to-world index.

### canonicalize

```python
canonicalize(**kwargs: Any) -> DataArray
```

Return a canonical, validated VoxelData array.

Parameters:

- #### **`**kwargs`**

  (`Any`, default: `{}` ) –

  Forwarded to canonicalize\_voxeldata.

Returns:

- `DataArray` –

  Canonical, validated VoxelData array.

### convert\_world\_units

```python
convert_world_units(
    units: str, *, inplace: bool = False
) -> DataArray
```

Express the geometry in another length unit, keeping physical positions.

The voxel-to-world affine and the translations of space transforms are rescaled, so every voxel stays at the same physical place: a grid with 1 mm spacing becomes a grid with 1000 um spacing. Samples and native voxel labels are unchanged. Use `set_world_units` instead to relabel the unit without rescaling.

Parameters:

- #### **`units`**

  (`str`) –

  Target length unit: `"mm"`, `"cm"`, `"m"`, `"um"`/`"µm"`, or `"nm"`.
- #### **`inplace`**

  (`bool`, default: `False` ) –

  Whether to modify the DataArray in-place, requiring all native voxel dims.

Returns:

- `DataArray` –

  DataArray whose world coordinates and space transforms use `units`.

Raises:

- `ValueError` –

  If the current or target unit is not a recognized length unit, or the DataArray has no voxel-to-world index.

### extract\_with\_labels

```python
extract_with_labels(
    labels: DataArray,
    reduction: Literal[
        "mean", "sum", "median", "min", "max", "var", "std"
    ] = "mean",
) -> DataArray
```

Aggregate samples by integer regions or overlapping mask layers.

Parameters:

- #### **`labels`**

  (`DataArray`) –

  Integer VoxelData label map, optionally spanning nonspatial data dimensions and stacked along `mask`. Background zero is excluded. Physical grids must agree.
- #### **`reduction`**

  (`('mean', 'sum', 'median', 'min', 'max', 'var', 'std')`, default: `"mean"` ) –

  Reduction applied to voxel samples in each region.

Returns:

- `DataArray` –

  Samples with voxel dimensions replaced by `region`, retaining nonspatial dimensions. Dask-backed signal data remain lazy.

Raises:

- `TypeError` –

  If labels do not have integer dtype.
- `ValueError` –

  If grids, dimensions, reduction, or labels are invalid.

**See Also**

voxeldata.extract.extract\_with\_labels : Module-level aggregation function.

### extract\_with\_mask

```python
extract_with_mask(
    mask: DataArray,
    *,
    join: Literal["exact", "inner"] = "exact",
) -> DataArray
```

Flatten selected mask samples into a `space` dimension.

Parameters:

- #### **`mask`**

  (`DataArray`) –

  Boolean or binary numeric VoxelData mask on the same physical grid. All mask dimensions are flattened, including extra feature axes.
- #### **`join`**

  (`('exact', 'inner')`, default: `"exact"` ) –

  How to match labels in mask order. Use `"exact"` for equal sets or `"inner"` to extract only overlapping labels on each indexed axis.

Returns:

- `DataArray` –

  Extracted samples with a `space` MultiIndex of native labels. Dask-backed signal data remain lazy.

Raises:

- `TypeError` –

  If the mask is not boolean or binary numeric.
- `ValueError` –

  If geometry, dimensions, or coordinates are incompatible.

**See Also**

voxeldata.extract.extract\_with\_mask : Module-level extraction function.

### flip

```python
flip(
    axis: str,
    *,
    center: TransformCenter = "geometry",
    inplace: bool = False,
) -> DataArray
```

Reflect world geometry without reversing the voxel array.

Parameters:

- #### **`axis`**

  (`str`) –

  Distinct world axis names, such as `"x"` or `"yx"`.
- #### **`center`**

  (`('origin', 'geometry')`, default: `"origin"` ) –

  Shared enclosing-box center or explicit world point in `(z, y, x)` order (or a mapping with those keys). `"origin"` uses the first sampled voxel and requires selecting all geometry dependencies first.
- #### **`inplace`**

  (`bool`, default: `False` ) –

  Whether to modify the original array, requiring all native voxel dims.

Returns:

- `DataArray` –

  Reflected array. See apply\_flip.

### get\_relative\_transform

```python
get_relative_transform(
    other: DataArray, via: str
) -> ndarray
```

Return the transform mapping this world space into `other`'s.

Parameters:

- #### **`other`**

  (`DataArray`) –

  Target VoxelData array.
- #### **`via`**

  (`str`) –

  Target space name of a transform stored on both arrays.

Returns:

- `(4, 4) numpy.ndarray` –

  Affine mapping this DataArray's world coordinates to `other`'s. Only affine transforms are supported for now; once nonlinear transforms exist, this will return a transform object instead.

Raises:

- `ValueError` –

  If either array lacks voxel-to-world geometry, or their world units differ.
- `KeyError` –

  If either array has no transform to `via` space.

### reindex\_voxels

```python
reindex_voxels(*, inplace: bool = False) -> DataArray
```

Rebase voxel coordinates to dense positions.

Parameters:

- #### **`inplace`**

  (`bool`, default: `False` ) –

  Whether to modify the DataArray in-place, requiring all native voxel dims.

Returns:

- `DataArray` –

  DataArray with voxel coordinates `0, 1, ..., n - 1`.

### reindex\_voxels\_like

```python
reindex_voxels_like(
    reference: DataArray,
    *,
    atol: float = 1e-06,
    inplace: bool = False,
) -> DataArray
```

Rebase voxel coordinates onto `reference`'s voxel labels.

Parameters:

- #### **`reference`**

  (`DataArray`) –

  DataArray whose voxel labels and affine should be adopted.
- #### **`atol`**

  (`float`, default: `1e-6` ) –

  Absolute tolerance for the world-coordinate alignment check.
- #### **`inplace`**

  (`bool`, default: `False` ) –

  Whether to modify the DataArray in-place, requiring all native voxel dims.

Returns:

- `DataArray` –

  DataArray aligned on `reference`'s voxel grid.

### remove\_transform

```python
remove_transform(
    name: str, *, inplace: bool = False
) -> DataArray
```

Remove the transform to the space called `name`.

Parameters:

- #### **`name`**

  (`str`) –

  Target space name of the transform to remove.
- #### **`inplace`**

  (`bool`, default: `False` ) –

  Whether to modify the DataArray in-place, requiring all native voxel dims.

Returns:

- `DataArray` –

  DataArray without the transform.

Raises:

- `KeyError` –

  If no transform to `name` space is stored.

### rotate

```python
rotate(
    angle: ArrayLike,
    axis: str | ArrayLike,
    *,
    center: TransformCenter = "geometry",
    degrees: bool = True,
    inplace: bool = False,
) -> DataArray
```

Rotate world geometry without resampling.

Parameters:

- #### **`angle`**

  (`float or (N,) array-like`) –

  Angle, or one angle per axis name.
- #### **`axis`**

  (`str or (3,) array-like`) –

  World names or vector in `(z, y, x)` order. Names rotate left to right about fixed world axes, following the right-hand rule in this order.
- #### **`center`**

  (`('origin', 'geometry')`, default: `"origin"` ) –

  Shared enclosing-box center or explicit world point in `(z, y, x)` order (or a mapping with those keys). `"origin"` uses the first sampled voxel and requires selecting all geometry dependencies first.
- #### **`degrees`**

  (`bool`, default: `True` ) –

  Whether to interpret angles in degrees rather than radians.
- #### **`inplace`**

  (`bool`, default: `False` ) –

  Whether to modify the original array, requiring all native voxel dims.

Returns:

- `DataArray` –

  Rotated array. See apply\_rotation.

### set\_transform

```python
set_transform(
    name: str, transform: Any, *, inplace: bool = False
) -> DataArray
```

Store the transform from world space to the space called `name`.

Parameters:

- #### **`name`**

  (`str`) –

  Target space name, such as `"brain"`; not `"world_to_brain"`.
- #### **`transform`**

  (`ArrayLike`) –

  Homogeneous `(4, 4)` affine, or a full stack in `geometry_dims` order, mapping world coordinates to `name` space. Both sides use `world_units`: a transform has no unit of its own. Only affine transforms are supported for now.
- #### **`inplace`**

  (`bool`, default: `False` ) –

  Whether to modify the DataArray in-place, requiring all native voxel dims.

Returns:

- `DataArray` –

  DataArray with the new transform.

Raises:

- `TypeError` –

  If `transform` is not an affine matrix or stack.
- `ValueError` –

  If the affine has an incompatible shape, non-finite values, or an invalid homogeneous last row.

### set\_voxel\_to\_world

```python
set_voxel_to_world(
    voxel_to_world: Any,
    *,
    units: str | None = None,
    geometry_dims: tuple[str, ...] | None = None,
    transforms: dict[str, Any] | None = None,
    inplace: bool = False,
) -> DataArray
```

Attach a new voxel-to-world affine.

This bootstraps geometry on a plain DataArray (one without a voxel-to-world index). Reconstruction through `.vd.unmask` also accepts geometry-free signals, using the mask's geometry instead. If the DataArray already carries space transforms and `transforms` is not provided, they are dropped with a warning: they are expressed relative to the old world space and cannot be carried over automatically. Use `apply` to change the world space while preserving them.

Parameters:

- #### **`voxel_to_world`**

  (`ArrayLike`) –

  Homogeneous `(4, 4)` affine, or a full stack in `geometry_dims` order.
- #### **`units`**

  (`str`, default: `None` ) –

  World coordinate unit. If not provided, keeps the existing unit, or defaults to `"mm"` for a plain DataArray.
- #### **`geometry_dims`**

  (`tuple[str, ...]`, default: `None` ) –

  Ordered nonspatial dimensions indexing the affine stack. A shared affine uses `()`. Stacks always require explicit names.
- #### **`transforms`**

  (`mapping[str, ArrayLike]`, default: `None` ) –

  Space transforms for the new geometry, keyed by target space name.
- #### **`inplace`**

  (`bool`, default: `False` ) –

  Whether to modify the DataArray in-place, requiring all native voxel dims.

Returns:

- `DataArray` –

  DataArray carrying the new voxel-to-world geometry.

### set\_world\_units

```python
set_world_units(
    units: str, *, inplace: bool = False
) -> DataArray
```

Relabel the world coordinate unit without rescaling the geometry.

Use `convert_world_units` to change unit while keeping physical positions.

Parameters:

- #### **`units`**

  (`str`) –

  New world coordinate unit.
- #### **`inplace`**

  (`bool`, default: `False` ) –

  Whether to modify the DataArray in-place, requiring all native voxel dims.

Returns:

- `DataArray` –

  DataArray with the new unit.

### translate

```python
translate(
    translation: ArrayLike, *, inplace: bool = False
) -> DataArray
```

Translate world geometry without resampling.

Parameters:

- #### **`translation`**

  (`(3,) array-like`) –

  World `(z, y, x)` translation in `.vd.world_units`.
- #### **`inplace`**

  (`bool`, default: `False` ) –

  Whether to modify the original array, requiring all native voxel dims.

Returns:

- `DataArray` –

  Translated array. See apply\_translation.

### unmask

```python
unmask(
    mask: DataArray, fill_value: float = 0.0
) -> DataArray
```

Reconstruct the full mask grid from positional `space` samples.

Available on geometry-free signals arrays; the mask supplies the output geometry. No acquisition metadata defaults or validation are applied.

Parameters:

- #### **`mask`**

  (`DataArray`) –

  Original boolean or binary numeric VoxelData mask. Supplies native labels, extra feature axes, units, geometry, and space transforms.
- #### **`fill_value`**

  (`float`, default: `0.0` ) –

  Value outside the mask; it must be representable in the signal dtype.

Returns:

- `DataArray` –

  Eager reconstructed VoxelData array. The signal name, attributes, and coordinates independent of `space` are preserved; samples are not label-realigned.

Raises:

- `TypeError` –

  If the mask is not boolean or binary numeric.
- `ValueError` –

  If mask geometry or signal dimensions/count are invalid, or `fill_value` cannot be represented in the signal dtype.

**See Also**

voxeldata.extract.unmask : Module-level reconstruction function.

### validate

```python
validate(**kwargs: Any) -> None
```

Validate that this DataArray follows the VoxelData model.

Parameters:

- #### **`**kwargs`**

  (`Any`, default: `{}` ) –

  Forwarded to validate\_voxeldata.

Returns:

- `None` –

  Validation raises on failure.

### zoom

```python
zoom(
    zoom: ArrayLike,
    *,
    center: TransformCenter = "geometry",
    inplace: bool = False,
) -> DataArray
```

Rescale world geometry without resampling.

Parameters:

- #### **`zoom`**

  (`float or (3,) array-like`) –

  Nonzero finite world scale factors. Negative values reflect.
- #### **`center`**

  (`('origin', 'geometry')`, default: `"origin"` ) –

  Shared enclosing-box center or explicit world point in `(z, y, x)` order (or a mapping with those keys). `"origin"` uses the first sampled voxel and requires selecting all geometry dependencies first.
- #### **`inplace`**

  (`bool`, default: `False` ) –

  Whether to modify the original array, requiring all native voxel dims.

Returns:

- `DataArray` –

  Rescaled array. See apply\_zoom.

The index behind the world coordinates `z`, `y`, and `x`, returned by `.vd.index`. Most code never needs it: the accessor exposes its affine, units, geometry dimensions, and space transforms.

## VoxelToWorldIndex

Bases: `Index`

Xarray index deriving world coordinates from geometry-dependent affines.

Owns `z`/`y`/`x` jointly; voxel and nonspatial dimensions retain their ordinary Xarray indexes. `geometry_dims` records affine batch-axis names and ordering, independently of the parent array order or acquisition timestamp dependencies. World coordinates have only geometry and active voxel dimensions. Coordinates remain lazy through index reconstruction and ordinary slicing.

World lookup requires a single geometry: first select a scalar on every geometry dimension, then select world coordinates in a separate `.sel` call. Xarray resolves their ordinary indexes separately from this world index.

Parameters:

- ### **`index`**

  (`CoordinateTransformIndex`) –

  Index wrapping a `VoxelToWorldTransform`.
- ### **`voxel_to_world`**

  (`ArrayLike`) –

  Homogeneous matrices in the transform's geometry dimension order.
- ### **`units`**

  (`str`, default: `"mm"` ) –

  Shared physical unit of the world coordinates.
- ### **`transforms`**

  (`mapping[str, ArrayLike]`, default: `None` ) –

  Space transforms keyed by target space name: each entry maps world space to the space named by its key. Values are affine for now: shared `(4, 4)` matrices or full geometry-shaped stacks, expressed in `units` like the world coordinates. Stored as `named_transforms`.

Methods:

- **`concat`** –

  Concatenate indexes along an existing geometry-dependent dimension.
- **`create_variables`** –

  Create coordinate variables from the wrapped transform index.
- **`equals`** –

  Check equality with another voxel-to-world index.
- **`from_affine`** –

  Create a voxel-to-world index from an affine.
- **`isel`** –

  Preserve voxel-to-world geometry through indexing.
- **`join`** –

  Reject implicit alignment of different world grids with a useful error.
- **`reindex_like`** –

  Reject implicit reindexing of different world grids with a useful error.
- **`rename`** –

  Rename dimensions and coordinates, keeping the wrapped transform consistent.
- **`sel`** –

  Select by world coordinates.
- **`with_named_transforms`** –

  Return a copy of this index with replaced space transforms.

Attributes:

- **`fixed_voxel_coords`** (`dict[str, float]`) –

  Voxel-space coordinate value pinned by a prior scalar `isel` selection.
- **`geometry_dims`** (`tuple[str, ...]`) –

  Return geometry-dependent dimension names in affine-axis order.
- **`voxel_dims`** (`tuple[str, ...]`) –

  Active voxel dimensions.

### fixed\_voxel\_coords

```python
fixed_voxel_coords: dict[str, float]
```

Voxel-space coordinate value pinned by a prior scalar `isel` selection.

The dimension was removed as an array dimension (e.g. by `.isel(k=0)`) but its contribution to the world coordinates is still tracked exactly, so it can later be reinstated by canonicalize\_voxeldata.

Returns:

- `dict[str, float]` –

  Pinned voxel-space coordinate value keyed by dimension name.

### geometry\_dims

```python
geometry_dims: tuple[str, ...]
```

Return geometry-dependent dimension names in affine-axis order.

Returns:

- `tuple[str, ...]` –

  Nonspatial dimensions selecting affine matrices; empty for shared geometry.

### voxel\_dims

```python
voxel_dims: tuple[str, ...]
```

Active voxel dimensions.

Returns:

- `tuple[str, ...]` –

  Active voxel dimension names.

### concat

```python
concat(
    indexes: Sequence[Index],
    dim: Hashable,
    positions: Iterable[Iterable[int]] | None = None,
) -> Self
```

Concatenate indexes along an existing geometry-dependent dimension.

Parameters:

- #### **`indexes`**

  (`sequence[Index]`) –

  Indexes to concatenate, in `xarray.concat`'s array order. Each must depend on the concatenation dimension. Other geometry labels, units, voxel coordinates, and fixed voxel dimensions must match.
- #### **`dim`**

  (`Hashable`) –

  Existing geometry dimension being concatenated. Spatial concatenation is not supported. Other geometry coordinates and voxel labels must match.
- #### **`positions`**

  (`iterable[iterable[int]]`, default: `None` ) –

  Explicit positions are not supported; omit to follow input order.

Returns:

- `VoxelToWorldIndex` –

  Index with concatenated geometry labels, affine stacks, and space transforms.

Raises:

- `ValueError` –

  If any index does not depend on `dim`, other geometry differs, or explicit concat positions are supplied.

### create\_variables

```python
create_variables(
    variables: Mapping[Any, Variable] | None = None,
) -> dict[Hashable, Variable]
```

Create coordinate variables from the wrapped transform index.

Parameters:

- #### **`variables`**

  (`mapping[Any, Variable]`, default: `None` ) –

  Unused compatibility argument required by Xarray's index API.

Returns:

- `dict[Hashable, Variable]` –

  World coordinate variables, keyed by coordinate name. Native voxel and nonspatial coordinates retain their own indexes.

### equals

```python
equals(
    other: Index,
    *,
    exclude: frozenset[Hashable] | None = None,
) -> bool
```

Check equality with another voxel-to-world index.

Parameters:

- #### **`other`**

  (`Index`) –

  Index to compare against.
- #### **`exclude`**

  (`frozenset[Hashable]`, default: `None` ) –

  Dimensions to ignore, as used by Xarray's alignment machinery when checking whether indexes can be concatenated along one of them (e.g. `xr.concat(..., dim="view")` first aligns every other dimension while excluding `"view"` from the comparison). Excluded geometry labels and affine values are not compared; remaining geometry labels, units, voxel coordinates, and fixed voxel dimensions must still match.

Returns:

- `bool` –

  Whether the two indexes have equal units, affines, and wrapped transforms (or, with geometry dimensions excluded, matching remaining geometry). Space transforms are not compared.

### from\_affine

```python
from_affine(
    active_voxel_coords: Mapping[str, ArrayLike],
    voxel_to_world: ArrayLike,
    *,
    units: str = "mm",
    geometry_coords: Mapping[str, ArrayLike] | None = None,
    transforms: Mapping[str, ArrayLike] | None = None,
) -> Self
```

Create a voxel-to-world index from an affine.

Parameters:

- #### **`active_voxel_coords`**

  (`mapping[str, array - like]`) –

  Ordered mapping from voxel dimension name (`k`/`j`/`i`) to its 1D voxel-space coordinates.
- #### **`voxel_to_world`**

  (`ArrayLike`) –

  Homogeneous affine, shared or stacked in `geometry_coords` order. Full affines map `(k, j, i)` columns to `(z, y, x)` rows.
- #### **`units`**

  (`str`, default: `"mm"` ) –

  Physical unit shared by every derived world coordinate.
- #### **`geometry_coords`**

  (`mapping[str, ArrayLike]`, default: `None` ) –

  Ordered 1D coordinate labels for arbitrary affine batch dimensions.
- #### **`transforms`**

  (`mapping[str, ArrayLike]`, default: `None` ) –

  Space transforms, each mapping world space to the space named by its key.

Returns:

- `VoxelToWorldIndex` –

  Index wrapping the resolved joint transform, always exposing world coordinates `z`/`y`/`x`.

### isel

```python
isel(
    indexers: Mapping[
        Any, int | slice | ndarray | Variable
    ],
) -> Self | None
```

Preserve voxel-to-world geometry through indexing.

A scalar indexer on a voxel dimension fixes that dimension (see `fixed_voxel_coords`) rather than dropping the geometry outright.

Parameters:

- #### **`indexers`**

  (`mapping[Any, int or slice or ndarray or Variable]`) –

  Indexers keyed by dimension name.

Returns:

- `VoxelToWorldIndex or None` –

  The indexed index, or `None` when the indexer is unsupported (a multi-dimensional fancy index) or every active dimension would be fixed.

### join

```python
join(other: Index, how: str = 'inner') -> Self
```

Reject implicit alignment of different world grids with a useful error.

Parameters:

- #### **`other`**

  (`Index`) –

  The other index Xarray is trying to align with this one.
- #### **`how`**

  (`str`, default: `"inner"` ) –

  Join method requested by Xarray.

Returns:

- `VoxelToWorldIndex` –

  This index, when `other` already represents the same world grid.

Raises:

- `ValueError` –

  If `other` represents a different world grid.

### reindex\_like

```python
reindex_like(other: Index) -> dict[Hashable, Any]
```

Reject implicit reindexing of different world grids with a useful error.

Parameters:

- #### **`other`**

  (`Index`) –

  The other index Xarray is trying to reindex against.

Returns:

- `dict[Hashable, Any]` –

  Empty positional indexers when `other` already represents the same world grid.

Raises:

- `ValueError` –

  If `other` represents a different world grid.

### rename

```python
rename(
    name_dict: Mapping[Any, Hashable],
    dims_dict: Mapping[Any, Hashable],
) -> Self
```

Rename dimensions and coordinates, keeping the wrapped transform consistent.

The default `xarray.Index.rename` only renames the base `CoordinateTransform` fields (`dims`, `coord_names`, `dim_size`); it does not touch this module's own transform-specific fields (`active_voxel_coords`, `fixed_voxel_coords`, and the affine's original dimension order), which would otherwise desync from the renamed dimensions.

Parameters:

- #### **`name_dict`**

  (`mapping[Any, Hashable]`) –

  Mapping of current coordinate names to desired names.
- #### **`dims_dict`**

  (`mapping[Any, Hashable]`) –

  Mapping of current dimension names to desired names.

Returns:

- `VoxelToWorldIndex` –

  Renamed index.

### sel

```python
sel(
    labels: dict[Any, Any], method=None, tolerance=None
) -> IndexSelResult
```

Select by world coordinates.

Each *requested* world coordinate is resolved independently per axis (supporting slices and single-axis queries, like an ordinary dimension coordinate) whenever its own affine row depends on exactly one voxel dimension -- true for every row on ordinary axis-aligned geometry, but also true for just one row of an otherwise-oblique affine (e.g. a probe swept along a physically world-aligned axis while the other two stay genuinely oblique). If any requested row depends on more than one voxel dimension, the whole query instead delegates to `CoordinateTransformIndex.sel`, which only supports point-wise `nearest` queries providing all axes at once. Affine terms that are zero up to single-precision noise are ignored when deciding which rows are axis-aligned. Labels sharing a dimension select one voxel per label, as with an ordinary Xarray index.

Geometry dimensions have separate ordinary indexes. Select a scalar on every geometry dependency before selecting world coordinates in a separate call, for example `.isel(view=0).sel(z=..., y=..., x=...)`.

Parameters:

- #### **`labels`**

  (`dict[Any, Any]`) –

  World coordinate labels to select, keyed by world coordinate name.
- #### **`method`**

  (`str`, default: `None` ) –

  Selection method. Unused when every requested axis resolves independently (per-axis selection always supports both exact and nearest lookup); forwarded to `CoordinateTransformIndex.sel` otherwise, defaulting to `"nearest"`.
- #### **`tolerance`**

  (`float`, default: `None` ) –

  Maximum absolute distance, in world units, between a requested label and the matched voxel's world coordinate, for exact and nearest lookup alike. If not provided, exact lookup uses `1e-8` to absorb float roundoff and nearest lookup accepts any label within the axis range. Point-wise lookup on oblique geometry follows the same rule per world axis: points outside the grid never match.

Returns:

- `IndexSelResult` –

  Resolved voxel-dimension indexers.

Raises:

- `ValueError` –

  If `data` still carries geometry-dependent (stacked) geometry and `labels` selects world coordinates; select all geometry dependencies first. Also if a range (slice) is requested on a world coordinate that depends on several voxel dimensions.
- `KeyError` –

  If a world coordinate label or point is farther than `tolerance` from every voxel (for nearest lookup, only when a tolerance is given), or falls outside the grid by more than `tolerance`.

### with\_named\_transforms

```python
with_named_transforms(
    transforms: Mapping[str, ArrayLike],
) -> Self
```

Return a copy of this index with replaced space transforms.

Parameters:

- #### **`transforms`**

  (`mapping[str, ArrayLike]`) –

  New space transforms. Each entry maps world space to the space named by its key.

Returns:

- `VoxelToWorldIndex` –

  Index sharing this index's voxel-to-world transform and units, with the new space transforms.

The functions below are the module-level forms of the accessor methods.

## apply\_affine

```python
apply_affine(
    da: DataArray,
    affine: NDArray[float64] | str,
    inplace: bool = False,
    *,
    geometry_dims: tuple[str, ...] | None = None,
) -> DataArray
```

Apply a world-space affine to a DataArray's world coordinates.

The transform is composed into the DataArray's `VoxelToWorldIndex`, derived world coordinates are regenerated, and the space transforms on that index are re-expressed against the new world space.

Parameters:

- ### **`da`**

  (`DataArray`) –

  Input scan with voxel-to-world geometry (a `VoxelToWorldIndex`).
- ### **`affine`**

  (`(4, 4) numpy.ndarray or str`) –

  Homogeneous world-space affine matrix to apply. If a string, the stored transform to the space of that name is applied.
- ### **`inplace`**

  (`bool`, default: `False` ) –

  Whether to modify the DataArray in-place, requiring all native voxel dims.
- ### **`geometry_dims`**

  (`tuple[str, ...]`, default: `None` ) –

  Named batch axes of a NumPy action. Omitted stacked actions use the existing geometry dimensions; shared actions use `()`. Explicit axes may select any nonspatial dimensions and are aligned by name.

Returns:

- `DataArray` –

  `da` with updated spatial coordinates and updated space transforms. No transform is removed: when `affine` is a string, that transform is kept as the identity, since world space now is that space. Scalar-selected voxel dimensions are restored unless modifying in place.

Raises:

- `ValueError` –

  If `da` lacks voxel-to-world geometry, if `affine` is invalid or has an incompatible shape, or if in-place mutation would restore voxel dimensions.
- `KeyError` –

  If `affine` is a string naming no stored transform.

Examples:

```pycon
>>> import numpy as np
>>> from voxeldata import create_voxeldata
>>> data = create_voxeldata(
...     np.zeros((3, 4, 5)), dims=("k", "j", "i"), voxel_to_world=np.eye(4)
... )
>>> shift = np.eye(4)
>>> shift[:3, 3] = [10.0, 5.0, 0.0]
>>> result = apply_affine(data, shift)
>>> float(result.coords["x"].isel(k=0, j=0, i=0))
10.0
```

## apply\_translation

```python
apply_translation(
    data: DataArray,
    translation: ArrayLike,
    *,
    inplace: bool = False,
) -> DataArray
```

Translate world geometry without resampling or changing voxel labels.

Parameters:

- ### **`data`**

  (`DataArray`) –

  VoxelData array to transform.
- ### **`translation`**

  (`(3,) array-like`) –

  Translation in world `(z, y, x)` order, in `data.vd.world_units`.
- ### **`inplace`**

  (`bool`, default: `False` ) –

  Whether to modify the original array, requiring all native voxel dims.

Returns:

- `DataArray` –

  Translated array, with space transforms re-expressed in the new world space. Scalar-selected voxel dims are restored unless modifying in place.

Raises:

- `ValueError` –

  If translation is not a finite real vector or geometry is invalid.

## apply\_rotation

```python
apply_rotation(
    data: DataArray,
    angle: ArrayLike,
    axis: str | ArrayLike,
    *,
    center: TransformCenter = "geometry",
    degrees: bool = True,
    inplace: bool = False,
) -> DataArray
```

Rotate world geometry without resampling.

Rotations follow the right-hand rule in ordered world `(z, y, x)` coordinates: +90 degrees about `x` maps `+z` onto `+y`.

Parameters:

- ### **`data`**

  (`DataArray`) –

  VoxelData array to transform.
- ### **`angle`**

  (`float or (N,) array-like`) –

  Angle, or one angle per axis name.
- ### **`axis`**

  (`str or (3,) array-like`) –

  World axis names, such as `"x"` or `"zyx"`, or a nonzero world vector. Names rotate left to right about fixed world axes and may repeat.
- ### **`center`**

  (`(origin, geometry)`, default: `"origin"` ) –

  Shared pivot in world units. `"geometry"` is the midpoint of the box enclosing all grids. `"origin"` is the first sampled voxel and requires selecting all geometry dependencies first. An explicit `(z, y, x)` point or mapping with `z`, `y`, `x` keys also gives a shared pivot. Extra mapping keys are ignored.
- ### **`degrees`**

  (`bool`, default: `True` ) –

  Whether to interpret angles in degrees rather than radians.
- ### **`inplace`**

  (`bool`, default: `False` ) –

  Whether to modify the original array, requiring all native voxel dims.

Returns:

- `DataArray` –

  Rotated array with unchanged samples and labels, and re-expressed space transforms. Scalar-selected voxel dims are restored unless modifying in place.

Raises:

- `ValueError` –

  If angles, axes, center, or geometry are invalid. A geometry center requires regular voxel coordinates.

## apply\_zoom

```python
apply_zoom(
    data: DataArray,
    zoom: ArrayLike,
    *,
    center: TransformCenter = "geometry",
    inplace: bool = False,
) -> DataArray
```

Rescale world geometry without resampling.

Parameters:

- ### **`data`**

  (`DataArray`) –

  VoxelData array to transform.
- ### **`zoom`**

  (`float or (3,) array-like`) –

  Nonzero finite scale factors in world `(z, y, x)` order. A scalar scales every axis. Negative factors reflect; unequal factors can shear an oblique voxel grid. Rotation and anisotropic zoom do not generally commute.
- ### **`center`**

  (`(origin, geometry)`, default: `"origin"` ) –

  Shared pivot: the center of the box enclosing all grids, the first sampled voxel (`"origin"`, requiring selection of all geometry dependencies), or an explicit world point in `(z, y, x)` order. Mappings require `z`, `y`, `x` keys; extra keys are ignored. Coordinates use `data.vd.world_units`.
- ### **`inplace`**

  (`bool`, default: `False` ) –

  Whether to modify the original array, requiring all native voxel dims.

Returns:

- `DataArray` –

  Rescaled array with unchanged samples and labels, and re-expressed space transforms. Scalar-selected voxel dims are restored unless modifying in place.

Raises:

- `ValueError` –

  If factors are zero or invalid, or center or geometry is invalid. A geometry center requires regular voxel coordinates.

## apply\_flip

```python
apply_flip(
    data: DataArray,
    axis: str,
    *,
    center: TransformCenter = "geometry",
    inplace: bool = False,
) -> DataArray
```

Reflect world geometry without reversing or resampling the voxel array.

Parameters:

- ### **`data`**

  (`DataArray`) –

  VoxelData array to transform.
- ### **`axis`**

  (`str`) –

  Distinct world axis names, such as `"x"` or `"yx"`. Order is irrelevant.
- ### **`center`**

  (`(origin, geometry)`, default: `"origin"` ) –

  Shared pivot: the center of the box enclosing all grids, the first sampled voxel (`"origin"`, requiring selection of all geometry dependencies), or an explicit world point in `(z, y, x)` order. Mappings require `z`, `y`, `x` keys; extra keys are ignored. Coordinates use `data.vd.world_units`.
- ### **`inplace`**

  (`bool`, default: `False` ) –

  Whether to modify the original array, requiring all native voxel dims.

Returns:

- `DataArray` –

  Reflected array with unchanged samples and labels, and re-expressed space transforms. Scalar-selected voxel dims are restored unless modifying in place.

Raises:

- `ValueError` –

  If axes are empty, repeated, or invalid, or center or geometry is invalid. A geometry center requires regular voxel coordinates.

## get\_bounding\_box

```python
get_bounding_box(
    data: DataArray,
) -> dict[str, tuple[float, float]]
```

Return the world-space bounding box of a VoxelData array.

The box encloses the full extent of every voxel, not just the voxel centers: the voxel-coordinate range of each `k`/`j`/`i` dim is extended by half a voxel at both ends before mapping through the voxel-to-world affine. The voxel size is `get_array_spacing` (so a singleton dim spans one voxel, and irregular voxel coordinates are rejected). The result is exact for any affine, including oblique ones, without materializing the lazily derived world coordinates: each world coordinate is an affine function of the voxel coordinates, so its extremes over the grid are attained at the corners of the (extended) voxel-coordinate box. For stacked geometry, the box encloses all grids. Select geometry dependencies first for a grid-specific bounding box.

Parameters:

- ### **`data`**

  (`DataArray`) –

  VoxelData array, normalized with canonicalize\_voxeldata (scalar-indexed voxel dims are restored as singletons before computing the bounds).

Returns:

- `dict[str, tuple[float, float]]` –

  World coordinate names `z`, `y`, `x` mapped to `(min, max)` bounds in `.vd.world_units`. The bounds enclose all geometries.

Raises:

- `TypeError` –

  If `data` is not an `xarray.DataArray`.
- `ValueError` –

  If `data` is not a valid VoxelData array, or if a voxel dim has irregular coordinates (no defined voxel extent).

Examples:

```pycon
>>> bbox = get_bounding_box(volume)
>>> bbox["z"][0]
```

## get\_geometry\_center

```python
get_geometry_center(data: DataArray) -> dict[str, float]
```

Return the midpoint of the world-space box enclosing all grids.

Parameters:

- ### **`data`**

  (`DataArray`) –

  VoxelData array, including cropped or scalar-selected voxel dimensions.

Returns:

- `dict[str, float]` –

  Shared center keyed by `z`, `y`, `x`, in `.vd.world_units`. Select geometry dependencies first for a grid-specific center.

Raises:

- `ValueError` –

  If the array is invalid or voxel coordinates are irregular.

## get\_relative\_transform

```python
get_relative_transform(
    da: DataArray, other: DataArray, via: str
) -> NDArray[float64]
```

Return the transform mapping `da`'s world space into `other`'s.

Computes `inv(other.vd.transforms[via]) @ da.vd.transforms[via]`, giving the transform that takes coordinates expressed in `da`'s world space and expresses them in `other`'s world space. Both arrays must carry a transform to the space named `via`.

Parameters:

- ### **`da`**

  (`DataArray`) –

  The source scan (origin world space).
- ### **`other`**

  (`DataArray`) –

  The scan whose world space is the target.
- ### **`via`**

  (`str`) –

  Target space name of a transform stored on both arrays (e.g. `"lab"`).

Returns:

- `(4, 4) numpy.ndarray` –

  Homogeneous affine matrix mapping `da`'s world coordinates to `other`'s world coordinates. Only affine transforms are supported for now; once nonlinear transforms exist, this will return a transform object instead.

Raises:

- `ValueError` –

  If either array lacks voxel-to-world geometry, or their world units differ.
- `KeyError` –

  If either array has no transform to `via` space.

## reindex\_voxels

```python
reindex_voxels(da: DataArray) -> DataArray
```

Rebase voxel coordinates to dense positions without moving world coordinates.

A VoxelData array's stored `voxel_to_world` affine is defined in terms of voxel *coordinate values*, which stay unchanged across cropping or striding by design (see `VoxelToWorldIndex`). Because of this, the affine generally does not describe where voxel *position* `(0, ..., 0)` sits in world space, or the world distance between consecutive positions, once `da` has been cropped or strided from a larger array. This replaces each voxel dimension's coordinate with `0, 1, ..., dim - 1` and rebuilds `voxel_to_world` so the resulting affine directly maps those dense positions to `da`'s existing world coordinates, producing a DataArray whose affine is directly usable by software that assumes dense, zero-based voxel indices (e.g. ITK, nilearn).

Parameters:

- ### **`da`**

  (`DataArray`) –

  Input scan with voxel-to-world geometry.

Returns:

- `DataArray` –

  `da` with voxel coordinates rebased to `0, 1, ..., dim - 1` and an updated `voxel_to_world` affine. World coordinates are unchanged. Each geometry retains its origin, direction, and spatial scalings. Rebasing is performed for every geometry without evaluating world coordinates. Scalar-selected voxel dims are restored first.

Raises:

- `ValueError` –

  If `da` lacks voxel-to-world geometry, or if world spacing is undefined for any voxel dimension.

## reindex\_voxels\_like

```python
reindex_voxels_like(
    data: DataArray,
    reference: DataArray,
    *,
    atol: float = 1e-06,
) -> DataArray
```

Rebase voxel coordinates onto `reference`'s voxel labels.

`data` and `reference`'s `voxel_to_world` affines can differ even when they describe the exact same world grid: the affine is defined in terms of voxel *coordinate values*, so two arrays occupying identical world positions can still carry different affines if their voxel dimensions happen to be labeled differently (e.g. `reference` was cropped or strided from a larger array, while `data` was freshly built with dense labels). This verifies the two occupy the same world grid, then relabels `data`'s voxel coordinates and affine to match `reference`'s exactly, so the two become directly alignable (`.sel()`, arithmetic, `xarray.align`, ...) by voxel label as well as by world position. Inputs with geometry dependencies must have matching geometry labels in the same order. Space transforms remain those of `data`, since relabeling voxel coordinates does not change its world space.

Parameters:

- ### **`data`**

  (`DataArray`) –

  Input scan with voxel-to-world geometry, physically aligned with `reference`.
- ### **`reference`**

  (`DataArray`) –

  DataArray whose voxel labels and affine `data` should adopt.
- ### **`atol`**

  (`float`, default: `1e-6` ) –

  Absolute tolerance, in `reference`'s physical units, for the world-coordinate alignment check between `data` and `reference`.

Returns:

- `DataArray` –

  `data` with voxel coordinates and `voxel_to_world` replaced by `reference`'s. World coordinates are unchanged, since `data` and `reference` are verified to already occupy the same world grid. Scalar-selected voxel dims of either array are restored first.

Raises:

- `ValueError` –

  If `data` or `reference` lacks voxel-to-world geometry, if their voxel dimensions or shapes differ, or if their world coordinates do not match within `atol`.

## get\_array\_origin

```python
get_array_origin(data: DataArray) -> dict[str, float]
```

Return the world location of the first sampled voxel.

Parameters:

- ### **`data`**

  (`DataArray`) –

  VoxelData array.

Returns:

- `dict[str, float]` –

  World origin keyed by world coordinate name.

Raises:

- `ValueError` –

  If `data` carries geometry with named dependencies (a stacked affine); select a scalar values on all geometry dimensions first.

> [!NOTE]
>
> **Notes**
>
> This returns the world location of array index `(0, ..., 0)`, i.e. the first sampled voxel, not necessarily the affine translation at voxel-space `(0, ..., 0)`. The two coincide only when the voxel coordinates themselves start at zero.

## get\_array\_spacing

```python
get_array_spacing(
    data: DataArray,
) -> dict[str, float | None]
```

Return physical spacing between adjacent array positions along voxel axes.

Parameters:

- ### **`data`**

  (`DataArray`) –

  VoxelData array.

Returns:

- `dict[str, float | None]` –

  World-space step lengths keyed by native voxel dimension. Retained voxel labels account for striding; irregular labels have undefined spacing.

ConfUSIus functions use `validate_voxeldata` and `canonicalize_voxeldata`, which add fUSI acquisition checks such as time metadata and one affine per `pose`. The generic versions below, also reached through `.vd.validate()` and `.vd.canonicalize()`, check the data model only.

## validate\_voxeldata

```python
validate_voxeldata(
    data: DataArray,
    *,
    require_time: bool = False,
    require_uniform_time: bool = False,
    uniformity_tolerance: float = 0.01,
    allow_extra_dims: bool = True,
    require_regular_spacing: bool = False,
    regular_spacing_tolerance: float = 0.01,
    regular_spacing_dims: RegularSpacingDims = "space",
    require_dtype: Any | None = None,
) -> None
```

Validate a DataArray against the VoxelData model without modifying it.

This requires non-empty native voxel dimensions (`k`, `j`, `i`), their coordinates, a matching `VoxelToWorldIndex` carrying world `z`/`y`/`x` coordinates, and dimensions ordered as `(*nonspatial_dims, k, j, i)`. Nonspatial dimensions, including optional `time`, may appear in any order. Every dimension coordinate is validated. Optional flags add requirements needed by a particular consumer. Use canonicalize\_voxeldata when scalar indexing may have removed a voxel dimension and the input should be canonicalized first.

Parameters:

- ### **`data`**

  (`DataArray`) –

  DataArray to validate.
- ### **`require_time`**

  (`bool`, default: `False` ) –

  Whether to require `time` with more than one coordinate value.
- ### **`require_uniform_time`**

  (`bool`, default: `False` ) –

  Whether to require `time` with more than one uniformly spaced coordinate value.
- ### **`uniformity_tolerance`**

  (`float`, default: `1e-2` ) –

  Maximum relative variation allowed between consecutive time intervals.
- ### **`allow_extra_dims`**

  (`bool`, default: `True` ) –

  Whether to allow dimensions outside `time`, `k`, `j`, and `i`.
- ### **`require_regular_spacing`**

  (`bool`, default: `False` ) –

  Whether to require regular spacing for selected numeric dimension coordinates.
- ### **`regular_spacing_tolerance`**

  (`float`, default: `1e-2` ) –

  Relative tolerance used to assess coordinate regularity.
- ### **`regular_spacing_dims`**

  (`('space', 'core', 'all')`, default: `"space"` ) –

  Dimensions to check for regular spacing. `"space"` checks `k`, `j`, and `i`; `"core"` checks present core dimensions; `"all"` checks every dimension.
- ### **`require_dtype`**

  (`Any`, default: `None` ) –

  Required data dtype or dtype class, passed to `numpy.issubdtype`.

Raises:

- `TypeError` –

  If `data` is not an `xarray.DataArray` or its dtype does not satisfy `require_dtype`.
- `ValueError` –

  If VoxelData geometry, dimensions, coordinates, spacing, or metadata validation fails.

## canonicalize\_voxeldata

```python
canonicalize_voxeldata(
    data: DataArray,
    *,
    preserve_dim_order: bool = False,
    **validate_kwargs: Any,
) -> DataArray
```

Return a canonical, validated VoxelData array.

Scalar indexing such as `data.isel(j=0)` removes `j` from the array dimensions but retains it as a scalar coordinate. This function restores every missing native voxel dimension (`k`, `j`, `i`) as a length-one dimension, rebuilds voxel-to-world geometry from the untouched affine, then by default orders dimensions as `(...extra_dims, time, k, j, i)`. Extra dimensions retain their relative order. Missing nonspatial dimensions are not restored. The normalized result is validated with validate\_voxeldata.

Parameters:

- ### **`data`**

  (`DataArray`) –

  DataArray to canonicalize and validate.
- ### **`preserve_dim_order`**

  (`bool`, default: `False` ) –

  Whether to keep the input order of all leading dimensions and retain coordinates' own dimension order. Native voxel axes are always placed last.
- ### **`**validate_kwargs`**

  (`Any`, default: `{}` ) –

  Keyword arguments forwarded to validate\_voxeldata.

Returns:

- `DataArray` –

  Canonicalized VoxelData array that satisfies the requested checks.

Raises:

- `TypeError` –

  If `data` is not an `xarray.DataArray`.
- `ValueError` –

  If a native voxel dimension is absent and has no scalar coordinate from which to restore it, its same-named coordinate is not scalar, or validation fails.
