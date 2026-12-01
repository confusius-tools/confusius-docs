# Signal extraction

Mask extraction, label aggregation, and reconstruction are implemented by the standalone [`voxeldata`](<https://github.com/confusius-tools/voxeldata>) package; ConfUSIus does not re-export them. Use the flat accessor methods `.vd.extract_with_mask`, `.vd.extract_with_labels`, and `.vd.unmask`, or import the functions below from `voxeldata`. They preserve existing timing metadata without adding acquisition defaults or validating fUSI timing semantics. ConfUSIus constructors, loaders, and explicit acquisition-aware validation retain that responsibility.

```python
signals = data.vd.extract_with_mask(mask)
regions = data.vd.extract_with_labels(labels, reduction="mean")
volume = signals.vd.unmask(mask)
```

Extraction works out of the box in VoxelData using Xarray. Flox acceleration and Dask-backed lazy arrays are optional backends there; ConfUSIus continues to install its existing analysis dependencies. VoxelData offers independent `accel` (flox) and `lazy` (Dask) extras, or `all` for both; no extra is needed for extraction.

Binary masks flatten all their dimensions into `space`, including extra feature axes used by decomposition and multipose GLM. Label maps likewise reduce all their dimensions, so a `(pose, k, j, i)` map pools each region across poses; a `mask` dimension stacks layers instead. A shared spatial map requires identical physical grids across geometry dependencies not included in the mask. Label aggregation supports overlapping layers and negative or repeated layer ids. `unmask` reconstructs eagerly and positionally, preserving the mask's native labels, units, geometry, and named frames. With flox, median may need explicit spatial rechunking.

## extract\_with\_mask

```python
extract_with_mask(
    data: DataArray,
    mask: DataArray,
    *,
    join: Literal["exact", "inner"] = "exact",
) -> DataArray
```

Extract samples over the dimensions of a binary VoxelData mask.

Mask dimensions are flattened into `space`, retaining other data dimensions and their coordinates. Selected mask-axis labels form a MultiIndex, suitable for `.unstack("space")` or `unmask` reconstruction.

Parameters:

- ### **`data`**

  (`DataArray`) –

  VoxelData array, optionally with nonspatial dimensions.
- ### **`mask`**

  (`DataArray`) –

  VoxelData mask on the same physical grid. Must be boolean or binary numeric: zero is background and one distinct nonzero value selects samples. Extra mask axes, such as view or channel, are flattened along with native voxel axes. A shared mask can span geometry dependencies only if their affine matrices agree; otherwise include or select those dependencies.
- ### **`join`**

  (`(exact, inner)`, default: `"exact"` ) –

  How to match shared dimension labels in mask order. `"exact"` requires equal label sets. `"inner"` keeps their intersection on each indexed dimension. Reordering or subsetting by label requires unique labels. Dimensions unlabeled on both arrays use equal-size positional correspondence.

Returns:

- `DataArray` –

  Samples with mask dimensions replaced by `space`. Signal data remain lazy when Dask-backed; mask values are evaluated for selection.

Raises:

- `ValueError` –

  If geometry, dimension labels, or units do not match. Scalar-selected voxel axes are restored first.
- `TypeError` –

  If the mask is not a boolean or binary numeric VoxelData array.

## extract\_with\_labels

```python
extract_with_labels(
    data: DataArray,
    labels: DataArray,
    reduction: Literal[
        "mean", "sum", "median", "min", "max", "var", "std"
    ] = "mean",
) -> DataArray
```

Aggregate voxel samples by integer regions or overlapping mask layers.

Background label zero is excluded. A flat map identifies regions by its nonzero integer values; stacked mask layers are identified by their `mask` coordinate, even when layers reuse the same integer id or overlap.

Parameters:

- ### **`data`**

  (`DataArray`) –

  VoxelData array with arbitrary nonspatial dimensions.
- ### **`labels`**

  (`DataArray`) –

  VoxelData label map with dimensions `(k, j, i)`, optionally preceded by nonspatial data dimensions such as `(view, k, j, i)` when grids differ along them, and optionally stacked along `mask`. Every label dimension other than `mask` is reduced: a region pools the samples carrying its id across all of them. Each stacked layer must contain exactly one distinct nonzero value. Geometry, units, and labels on shared dimensions must match the data. A map without a geometry dimension of the data is shared along it, which requires equal grids; otherwise include that dimension in the map or select a geometry first.
- ### **`reduction`**

  (`(mean, sum, median, min, max, var, std)`, default: `"mean"` ) –

  Reduction applied across voxel samples belonging to each region.

Returns:

- `DataArray` –

  Region-aggregated samples, retaining data dimensions absent from the labels and replacing the others with `region`.

Raises:

- `TypeError` –

  If labels are not an integer VoxelData array.
- `ValueError` –

  If grids do not match, labels have a dimension other than `mask` that data lacks, the reduction is unsupported, labels are all background, or a stacked layer has zero or multiple distinct ids.

> [!NOTE]
>
> **Notes**
>
> Uses Xarray's grouped reductions, automatically accelerated by flox when installed and enabled. Dask-backed signal data remain lazy. With flox, median requires each group to fit within a single Dask chunk; explicitly rechunk the spatial dimensions when needed, otherwise the backend raises its own error (currently `pandas.errors.InvalidIndexError`). Label metadata are evaluated eagerly to determine groups. No modality-specific acquisition metadata are required.

## unmask

```python
unmask(
    signals: ndarray | DataArray,
    mask: DataArray,
    new_dims: list[str] | None = None,
    new_dims_coords: dict[str, ndarray] | None = None,
    attrs: dict | None = None,
    fill_value: float = 0.0,
) -> DataArray
```

Reconstruct a voxel grid from samples and their original spatial mask.

Parameters:

- ### **`signals`**

  (`ndarray or DataArray`) –

  Samples shaped `(..., space)`, one value per selected mask voxel. A DataArray must have `space` last; its name, attributes, and every coordinate that does not depend on `space` are preserved.
- ### **`mask`**

  (`DataArray`) –

  Boolean or binary numeric VoxelData mask. Supplies native voxel labels, any extra feature axes, units, geometry dependencies, and named frames.
- ### **`new_dims`**

  (`list[str]`, default: `None` ) –

  Leading dimension names for NumPy input. If not provided, use `dim_0`, `dim_1`, and so on. Ignored for DataArray input.
- ### **`new_dims_coords`**

  (`dict[str, ndarray]`, default: `None` ) –

  Leading dimension coordinates for NumPy input. Missing coordinates use zero-based positions. Ignored for DataArray input.
- ### **`attrs`**

  (`dict`, default: `None` ) –

  Attributes to attach to the reconstructed array. If not provided, a DataArray's own attributes are kept and NumPy input gets none.
- ### **`fill_value`**

  (`float`, default: `0.0` ) –

  Value assigned outside the mask. It must be representable in the signal dtype; convert integer signals to float before filling with NaN.

Returns:

- `DataArray` –

  Samples restored into the mask's complete grid, including extra feature axes. Geometry dependencies and named frames are supplied by the mask.

Raises:

- `TypeError` –

  If signals have an unsupported type or the mask is not boolean/binary.
- `ValueError` –

  If mask geometry or dimensions are invalid, signal count does not match, leading dimension names/coordinates are inconsistent, or `fill_value` cannot be represented in the signal dtype.

> [!NOTE]
>
> **Notes**
>
> Reconstruction is eager, including when a DataArray holds Dask-backed signals. Mask and signal sample ordering must correspond; a `space` MultiIndex is not used to realign samples automatically.
