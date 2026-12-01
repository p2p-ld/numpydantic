# Changelog

## 2.*

### 2.0.1 - 2026-11-10

This is just a release to finalize the [JOSS Review](https://github.com/openjournals/joss-reviews/issues/11097)
by incorporating final edits to the paper and to create a release on Zenodo - no changes to the code.

### 2.0.0 - 2026-11-05

2.0 is here baby! 
The string microsyntax is officially deprecated,
and numpydantic now uses *real actual python types* consistent with numpy's type annotations everywhere.
String syntax will be supported until 3.0 and then removed.
There are a number of large changes, so check the readme before updating!!!

**Breaking**

- `Shape` no longer uses `nptyping`'s string machinery. To type checkers, `Shape` is `tuple`,
  and at runtime `Shape[...]` returns the equivalent `tuple[...]`. See [syntax](syntax.md).
  The string form will be deprecated but maintained until numpydantic 3.0, and then removed.
- `...` outside of a string now repeats the dimension before it, as in `tuple[X, ...]`:
  `Shape[L[2], ...]` is any number of dimensions of length 2.
  Use `*Repeat` for any number of dimensions of any size.
- Named dimensions in string shapes, like `Shape["Dim, Dim"]`, are no longer supported.
  Use a shape typevar instead, like `Shape[N, N]`.
- A shape item that isn't a dimension, like `Shape[str]`, `Shape[L[3], None]`,
  or a nested repeat like `Shape[*tuple[..., ...]]`, now raises
  `InvalidShapeExpressionError` when the shape is declared,
  rather than failing every validation.
- Range bounds must be `Literal` ints or `int`, e.g. `Range[L[2], L[4]]` rather than `Range[2, 4]`.
- The vendored copy of `nptyping` has been removed, along with `numpydantic.vendor`.
- A bad shape argument to `NDArray[...]` now raises `numpydantic.exceptions.InvalidShapeExpressionError`
  rather than nptyping's `InvalidArgumentsError`.
- `NDArray` is no longer a `Protocol` with a metaclass. `NDArray[shape, dtype]` is now a generic alias,
  so `typing.get_args` returns its normalized shape and dtype, and equivalent annotations are equal.
  In the normalized shape, a dimension repeated at the end is `typing.Unpack[tuple[X, ...]]`,
  however it was written, since pydantic loses the unpacking of `*tuple[X, ...]`
  when it parametrizes a generic model.
  Calling it and `isinstance(x, NDArray[shape, dtype])` still validate,
  but `isinstance(x, NDArray)` without arguments is now an ordinary class check.
  `NDArrayMeta` has been removed.
- [`#44`](https://github.com/p2p-ld/numpydantic/issues/44) - The zarr interface now requires `zarr>=3.1`.
  Arrays written with zarr 2 can still be read.
  - zarr 3 can't store arrays of python objects, so zarr arrays of `datetime` objects
    or other pickled objects are no longer supported. Use `np.datetime64` arrays instead,
    which validate against both `np.datetime64` and `datetime` annotations.
  - Round-trip JSON dumps of zarr arrays have changed: `info` is now the array's metadata
    as defined by the zarr spec, `path` has no leading `/`, and `object_cls` has been removed.
  - `hexdigest` has moved out of `info` to its own field, and is only included
    when `hash_array` is `True` in the serialization context. It is now a SHA256 of the
    raw bytes of the files that make up the array, which can be checked without zarr.
    It's made by {func}`.zarr.hexdigest`, which is experimental and likely to change.
  - zarr 3 arrays don't support `len()`.

**Fixed**

- Array metadata in `info` is no longer searched for paths to relativize
  when dumping to JSON
- Zero-length zarr arrays now keep their shape when round-tripped through JSON
- [`#99`](https://github.com/p2p-ld/numpydantic/pull/99) - Add new mypy type stub locations for `ones` and `full`
- [`#92`](https://github.com/p2p-ld/numpydantic/issues/92), [`#108`](https://github.com/p2p-ld/numpydantic/pull/108) - 
  `NDArraySchema` annotations now correctly create JSON schemas equivalent to `NDArray`
- A `TypeVar` as the shape of `NDArray[S, dtype]` no longer discards the dtype,
  and a `TypeVar` dtype now means any dtype
- The mypy plugin no longer crashes on `str`, `bytes`, `datetime`, `timedelta`, and `object` dtypes,
  or on dtypes that aren't numpy types, like `list`, which are treated as arrays of objects (`numpy.object_`)

**Added**

- [`#85`](https://github.com/p2p-ld/numpydantic/issues/85), [`#102`](https://github.com/p2p-ld/numpydantic/pull/102) - 
  support mypy configuration via a `mypy.ini` file 
- `Range[low, high]` for dimensions whose size is within an inclusive range
- Dimensions with several sizes, like `Shape[L[3, 5]]`, and unions of dimensions,
  like `Shape[L[3] | Range[L[6], L[7]]]`
- `Repeat`, used like `Shape[L[3], *Repeat]` for any number of trailing dimensions,
  `Shape[L[3], *Repeat[L[2]]]` for any number of 2s, or `Shape[L[3], *Repeat[N]]`
  for any number of dimensions that are all the same size
- `Any` as one dimension, like `Shape[L[3], Any]` or numpy's own `tuple[Any, ...]`,
  is a dimension of any size, like `int`
- Labelled dimensions with `Annotated`, like `Shape[Annotated[L[3], "x"]]`
- Zero-dimensional shapes with `Shape[()]`
- Unpacked tuples are flattened into shapes, so shapes can be composed from aliases
- The mypy plugin checks that a range fits within the range it is assigned to
- `unshape()` forgets an array's static shape so it can be assigned to a literal shape
- `transposed()` reverses the static shape of an array transposed with `.T`, for up to 5 dimensions
- `unliteral()` forgets an array's static sizes, keeping its number of dimensions
- Variable-length string arrays in zarr
- (Experimental) Shape typevars: a `TypeVar` in a shape, like `Shape[N, N]`, 
  which has the same size everywhere it's used,
  including across the fields of a generic model, 
  where they're fixed once the model is made.
  Parametrizing a model replaces them.
  Shape typevars can be bound to a size, like `TypeVar("N", bound=int)`,
  or constrained to sizes, like `TypeVar("N", L[3], L[4])`.
  - The mypy plugin refuses calls that give a shape typevar different sizes,
    including arrays that are items of a list or dict written in the call.
  - The mypy plugin checks sizes against a shape typevar's `Range` bound or constraints.
    To the plugin, a `Range` outside of a shape, like in a `TypeVar`'s bound,
    is a range rather than `int`.

**Deprecated**

- The string form of shapes, like `Shape["3, 4"]`, emits a `DeprecationWarning`
  and will be removed in 3.0.

**Testing**

- Type checker test files are controlled by header and inline metadata:
   - in `incorrect/` directories mark each line that should be refused
     with `# E: message`, or `# E[mypy]:` / `# E[pyright]:` for a line only one checker refuses.
     A test fails if a marked line isn't refused, if any other line is,
     or if mypy's error doesn't contain the marker's message.
     Before, these tests only checked that the checker reported an error somewhere in the file. 
   - A type checker test file can be skipped (`skip = "reason"`) or expected to fail
   - (`xfail = "reason"`) for one checker in its `# /// typecheck` block,
   - or require a version of python, like `requires = { python = ">=3.12" }`.

**Packaging**

- [`#80`](https://github.com/p2p-ld/numpydantic/issues/80), [`#95`](https://github.com/p2p-ld/numpydantic/pull/95) - Use `dependency-groups`


## 1.*

### 1.10.*

#### 1.10.0 - 26-06-22

**Fixed**

- [`#58`](https://github.com/p2p-ld/numpydantic/pull/58) -
  The mypy plugin would incorrectly set the ndarray type on the pydantic model *body*
  rather than in the `__init__` method, causing invalid attribute access errors.
  The type is now correctly set as `ndarray` on the class body,
  and as a union of interface input types in the `__init__` method
- [`#58`](https://github.com/p2p-ld/numpydantic/pull/58) - 
  Numpy constructor inference for numpy>=2.5 was broken, as the fully qualified names of the constructors
  gained annotations in `numpy._core.multiarray`. These have been restored.

**Added**

- [`#58`](https://github.com/p2p-ld/numpydantic/pull/58) -
  Support for using `tuple[]` instead of `Shape` in `NDArray` annotations
- [`#58`](https://github.com/p2p-ld/numpydantic/pull/58) -
  Support for using `int` instead of `'*'` to declare a dimension can be any size.

**Changed**

- [`#58`](https://github.com/p2p-ld/numpydantic/pull/58) -
  The `NDArray` class is now a Protocol at runtime, 
  and now statically typechecks as a numpy array for non-mypy static type checkers,
  greatly improving compatibility.

**Removed**

- [`#58`](https://github.com/p2p-ld/numpydantic/pull/58) -
  The dynamically generated `ndarray.pyi` and its corresponding `meta.py` were removed,
  as the type is now statically assigned to `np.ndarray`.
  Extended input type checking has been fully moved to the mypy plugin.

**Testing**

- [`#58`](https://github.com/p2p-ld/numpydantic/pull/58) -
  Add support for `None` annotation shapes mapping to `Any`.

### 1.9.*

#### 1.9.1 - 26-06-08

**Added**

- [#71](https://github.com/p2p-ld/numpydantic/pulls/71) - 
  An `object_cls` field in roundtripped JSON now indicates the python class for object arrays.
  When deserializing, attempt to cast the values back to those classes.
- [#71](https://github.com/p2p-ld/numpydantic/pulls/71) - 
  A generic `dtype.Datetime` union for {class}`numpy.datetime64` and {class}`datetime.datetime` objects.

**Fixed**

- [#46](https://github.com/p2p-ld/numpydantic/issues/46) - [@gaoflow](https://github.com/gaoflow) -
  A `datetime` annotation now accepts both a numpy `datetime64` array and an
  object array of python `datetime` objects. `datetime` maps to
  `np.datetime64 | datetime` so either form validates.
- [#71](https://github.com/p2p-ld/numpydantic/pulls/71) - 
  Support for serializing/roundtripping {class}`datetime.datetime` objects

#### 1.9.0 - 26-06-05

**Breaking**

- Drop numpy<2.0 support - it's been two years. numpy 1 doesn't support typing with shapes and dtypes! 

**Added**
Mypy type checking has arrived! See the full details in the [Typechecker Integration](typecheckers) page.

Static type checking for shape and dtype constraints is real!

### 1.8.*

#### 1.8.1 - 26-04-13

**Added**

- [#67](https://github.com/p2p-ld/numpydantic/pull/67) -
  When using `NDArraySchema` with one of the Proxy classes (like VideoProxy, HDF5Proxy),
  allow their nonstandard input types to be used:
  e.g. allow a Path to be used for a `VideoProxy` annotation like

  ```python
  class MyModel(BaseModel):
      video: Annotated[VideoProxy, NDArraySchema()]
  
  instance = MyModel(video=Path("some_video.avi"))
  ```
  
  Create a `Proxy` class that provides a reference to the interface that the proxy is for,
  and then use the interface's input types in the instancecheck.

#### 1.8.0 - 26-02-26

**Version Support**

- [#63](https://github.com/p2p-ld/numpydantic/pull/63) -
  Drop support for python 3.9, add (testing) support for 3.14

**Added**

- [#41](https://github.com/p2p-ld/numpydantic/issues/41)
  [#62](https://github.com/p2p-ld/numpydantic/issues/62)
  [#64](https://github.com/p2p-ld/numpydantic/pull/64) -
  Add a {func}`.NDArraySchema` Annotated style specification to support static type checkers:

```python
from numpydantic import NDArraySchema

class MyModel(BaseModel):
  array: Annotated[np.ndarray, NDArraySchema((1, 2, 3), np.uint8)]
```

- Allow shape to be used as a callable rather than a `[]` generic
- Allow shape to accept shape arguments as `*args` rather than a single string

**Testing**

- Added pyright testing

### 1.7.*

#### 1.7.0 - 25-10-10

**Bugfix**

- [#60](https://github.com/p2p-ld/numpydantic/issues/60), [#61](https://github.com/p2p-ld/numpydantic/pulls/61) - 
  Support the edge case of leading zero-length dimensions while round tripping to JSON

**Added**

- [#61](https://github.com/p2p-ld/numpydantic/pulls/61) -
  Serialize `shape` in `round_trip` mode, and attempt to reshape when validating from round trip.
  This supports the edge case of a leading zero-length dimension.
- Since the `dtype` of an array of objects can't be detected when there are no objects,
  allow `Any` to be used in validation to indicate that the dtype could be anything/is unknowable.

**Testing**

- Use static lists rather than generators in test case `merged_product` collections
  rather than a generator to avoid the footgun of exhausting a generator once,
  and then on the next iteration it appears as an empty collection,
  which would cause tests to invisibly not be run.

### 1.6.*

#### 1.6.11 - 25-08-13

**Static Typing**

- [#55](https://github.com/p2p-ld/numpydantic/pull/55) - ([@jorenham](https://github.com/jorenham)) - 
  add `py.typed` for signaling static typing support
- [#56](https://github.com/p2p-ld/numpydantic/pull/56) - Basic mypy compatibility
  - Add `Generic` params to `NDArray` and `Shape` 
    to suppress warnings about improper param counts

**Removed**

- `nptyping.Immutable` metaclass and immutable overrides in Shape.
  This is not considered a breaking change because (not) inheriting from or mutating
  numpydantic objects is not considered part of the public API,
  and these metaclasses serve very little function beyond being obnoxious.

**Docs**

- Some clarification on using `Literal` for shapes to better support static checkers
- Updating the NDArray docstring

**Testing**

- Add `mypy` testing
- Fix linkml tests, as linkml uses uv not poetry now
- Coveralls is increasingly flaky, don't make that fail tests.

#### 1.6.10 - 25-08-04

**Bugfix**

- [#52](https://github.com/p2p-ld/numpydantic/issues/52), [#53](https://github.com/p2p-ld/numpydantic/pull/53) - 
  Scalars were incorrectly not coerced to arrays, 
  and serialization failed with an unintelligible error message.
  Add specific support and tests for scalar data, 
  ensuring they are coerced to arrays
  in both python and JSON serialization.

**Docs**
- Improve the description of dtype handling in the docs :)

#### 1.6.9 - 25-05-09

**Bugfix**

- [#48](https://github.com/p2p-ld/numpydantic/issues/48), [#49](https://github.com/p2p-ld/numpydantic/pull/49) - 
  Pydantic 2.11 changed the way that they resolve and iterate through referenced schemas, 
  since that was a significant source of import latency.

  Previously, in order to use pydantic models as the dtype in an array, 
  we had to use a private method of the handler 
  in order to materialize a json schema reference to the model. 
  Using private interfaces is always fragile, and we 
  had noted that at the time.

  The fix is so simple haters will say it's fake! 
  We just copy the pydantic schema from the model. 
  This has the benefit of no longer using the private method of the handler, 
  but it may be slow since it involves copying the model core_schema 
  rather than letting pydantic handle the references.

**Testing**

- Added tests against old pydantic versions to matrix

#### 1.6.8 - 25-03-10

**Bugfix**

- [#46](https://github.com/p2p-ld/numpydantic/issues/46), [#47](https://github.com/p2p-ld/numpydantic/pull/47) - 
  Correctly handle `np.datetime64` types. Typically `datetime.datetime` would be used to be generic across interfaces,
  but special types like `np.datetime64` were incorrectly rejected because they have a special type function/class
  relationship similar to `np.str_`. Make dtype checking also check the `dtype.type` attribute, if present.

#### 1.6.7 - 25-01-23

**UX**

- [#42](https://github.com/p2p-ld/numpydantic/issues/42), [#43](https://github.com/p2p-ld/numpydantic/pulls/43) - 
  Use an `ImportWarning` rather than a `UserWarning` when a stubfile can't be generated and saved
  (e.g. due to a read-only filesystem or permissions error) so it only shows in CI and not at runtime.
- [#44](https://github.com/p2p-ld/numpydantic/issues/44) - Zarr 3.0 changed a ton about how zarr works,
  so until we can adapt the interface, put an upper bound of `<3.0.0` for zarr

#### 1.6.6 - 24-12-13

**Bugfix**
- [#38](https://github.com/p2p-ld/numpydantic/issues/38), [#39](https://github.com/p2p-ld/numpydantic/pull/39) -
  - JSON Schema generation failed when the `dtype` was embedded from dtypes that lack a `__name__` attribute.
    An additional check was added for presence of `__name__` when embedding.
  - `NDArray` types were incorrectly cached s.t. pipe-union dtypes were considered equivalent to `Union[]`
    dtypes. An additional tuple with the type of the args was added to the cache key to disambiguate them.
- [#38](https://github.com/p2p-ld/numpydantic/issues/38), [#40](https://github.com/p2p-ld/numpydantic/pull/40) - 
  - Tuple dtypes were naively checked by just testing for whether the given dtype was contained by the tuple,
    ignoring special cases like string type checking. Tuple dtypes are now checked recursively with the same
    logic as all other type checking.
  - Zarr treats `dtype=str` as numpy type `O` - added special case when validating from JSON to cast to `np.str_`

**Testing**
- [#39](https://github.com/p2p-ld/numpydantic/pull/39) - Test that all combinations of shapes, dtypes, and interfaces
  can generate JSON schema.
- [#39](https://github.com/p2p-ld/numpydantic/pull/39) - Add python 3.13 to the testing matrix.
- [#39](https://github.com/p2p-ld/numpydantic/pull/39) - Add an additional `marks` field to ValidationCase
  for finer-grained control over running tests.
- [#40](https://github.com/p2p-ld/numpydantic/pull/40) - Explicitly test for `np.str_` annotation dtypes alone and 
  in tuples.

#### 1.6.5 - 24-12-04 - Bump Pydantic Minimum

**Bugfix**
- [#36](https://github.com/p2p-ld/numpydantic/issues/36), [#37](https://github.com/p2p-ld/numpydantic/pull/37) - [@gerhardadler](https://github.com/gerhardadler) identifies that serialization context was only introduced in pydantic 2.7, minimum pydantic version has been updated accordingly

#### 1.6.4 - 24-10-11 - Combinatoric Testing

PR: https://github.com/p2p-ld/numpydantic/pull/31


We have rewritten our testing system for more rigorous tests,
where before we were limited to only testing dtype or shape cases one at a time,
now we can test all possible combinations together!

This allows us to have better guarantees for behavior that all interfaces
should support, validating it against all possible dtypes and shapes.

We also exposed all the helpers and array testing classes for downstream development
so that it would be easier to test and validate any 3rd-party interfaces
that haven't made their way into mainline numpydantic yet - 
see the {mod}`numpydantic.testing` module.

See the [testing documentation](./contributing/testing.md) for more details.

**Bugfix**
- Previously, numpy and dask arrays with a model dtype would fail json roundtripping
  because they wouldn't be correctly cast back to the model type. Now they are.
- Zarr would not dump the dtype of an array when it roundtripped to json,
  causing every array to be interpreted as a random integer or float type.
  `dtype` is now dumped and used when deserializing.


#### 1.6.3 - 24-09-26

**Bugfix**
- h5py v3.12.0 was actually fine, but we did need to change the way that
  the hdf5 tests work to not hold the file open during the test. Easy enough change.
  the version cap has been removed from h5py (which is optional anyway,
  so any version could be installed separately)

#### 1.6.2 - 24-09-25

Very minor bugfix and CI release

PR: https://github.com/p2p-ld/numpydantic/pull/26

**Bugfix**
- h5py v3.12.0 broke file locking, so a temporary maximum version cap was added
  until that is resolved. See [`h5py/h5py#2506`](https://github.com/h5py/h5py/issues/2506)
  and [`#27`](https://github.com/p2p-ld/numpydantic/issues/27)
- The `_relativize_paths` function used in roundtrip dumping was incorrectly
  relativizing paths that are intended to refer to paths within a dataset,
  rather than a file. This, as well as windows-specific bugs was fixed so that
  directories that exist but are just below the filesystem root (like `/data`)
  are excluded. If this becomes a problem then we will have to make the
  relativization system a bit more robust by specifically enumerating which
  path-like things are *not* intended to be paths.

**CI**
- `numpydantic` was added as an array range generator in `linkml` 
  ([`linkml/linkml#2178`](https://github.com/linkml/linkml/pull/2178)),
  so tests were added to ensure that changes to `numpydantic` don't break
  linkml array range generation. `numpydantic`'s tests are naturally a
  superset of the behavior tested in `linkml`, but this is a good
  paranoia check in case we drift substantially (which shouldn't happen).

#### 1.6.1 - 24-09-23 - Support Union Dtypes

It's now possible to do this, like it always should have been

```python
class MyModel(BaseModel):
    array: NDArray[Any, int | float]
```

**Features** 
- Support for Union Dtypes

**Structure**
- New `validation` module containing `shape` and `dtype` convenience methods
  to declutter main namespace and make a grouping for related code
- Rename all serialized arrays within a container dict to `value` to be able
  to identify them by convention and avoid long iteration - see perf below.

**Perf**
- Avoid iterating over every item in an array trying to convert it to a path for
  a several order of magnitude perf improvement over `1.6.0` (oops)

**Docs**
- Page for `dtypes`, mostly stubs at the moment, but more explicit documentation
  about what kind of dtypes we support.


#### 1.6.0 - 24-09-23 - Roundtrip JSON Serialization

Roundtrip JSON serialization is here - with serialization to list of lists,
as well as file references that don't require copying the whole array if 
used in data modeling, control over path relativization, and stamping of
interface version for the extra provenance conscious.

Please see [serialization](./serialization.md) for narrative documentation :)

**Potentially Breaking Changes**
- See [development](./development.md) for a statement about API stability
- An additional {meth}`.Interface.deserialize` method has been added to
  {meth}`.Interface.validate` - downstream users are not intended to override the
  `validate method`, but if they have, then JSON deserialization will not work for them.
- `Interface` subclasses now require a `name` attribute, a short string identifier for that interface,
  and a `json_model` that inherits from {class}`.interface.JsonDict`. Interfaces without
  these attributes will not be able to be instantiated.
- {meth}`.Interface.to_json` is now an abstract method that all interfaces must define.

**Features**
- Roundtrip JSON serialization - by default dump to a list of list arrays, but
  support the `round_trip` keyword in `model_dump_json` for provenance-preserving dumps
- JSON Schema generation has been separated from `core_schema` generation in {class}`.NDArray`.
  Downstream interfaces can customize json schema generation without compromising ability to validate.
- All proxy classes must have an `__eq__` dunder method to compare equality -
  in proxy classes, these compare equality of arguments, since the arrays that
  are referenced on disk should be equal by definition. Direct array comparison
  should use {func}`numpy.array_equal`
- Interfaces previously couldn't be instantiated without explicit shape and dtype arguments,
  these have been given `Any` defaults.
- New {mod}`numpydantic.serialization` module to contain serialization logic.

**New Classes**
See the docstrings for descriptions of each class
- `MarkMismatchError` for when an array serialized with `mark_interface` doesn't match
  the interface that's deserializing it
- {class}`.interface.InterfaceMark`
- {class}`.interface.MarkedJson`
- {class}`.interface.JsonDict`
  - {class}`.dask.DaskJsonDict`
  - {class}`.hdf5.H5JsonDict`
  - {class}`.numpy.NumpyJsonDict`
  - {class}`.video.VideoJsonDict`
  - {class}`.zarr.ZarrJsonDict`

**Bugfix**
- [`#17`](https://github.com/p2p-ld/numpydantic/issues/17) - Arrays are re-validated as lists, rather than arrays
- Some proxy classes would fail to be serialized because they lacked an `__array__` method.
  `__array__` methods have been added, and tests for coercing to an array to prevent regression.
- Some proxy classes lacked a `__name__` attribute, which caused failures to serialize
  when the `__getattr__` methods attempted to pass it through. These have been added where needed.

**Docs**
- Add statement about versioning and API stability to [development](./development.md)
- Add docs for serialization!
- Remove stranded docs from hooks and monkeypatch
- Added `myst_nb` to docs dependencies for direct rendering of code and output

**Tests**
- Marks have been added for running subsets of the tests for a given interface,
  package feature, etc.
- Tests for all the above functionality



### 1.5.*

#### 1.5.3 - 24-09-03 - Bugfix, type checking for empty HDF5 datasets

- [#16](https://github.com/p2p-ld/numpydantic/pull/16): Empty HDF5 datasets shouldn't break validation
  if the NDArray spec allows Any shaped arrays.

#### 1.5.2 - 24-09-03 - `datetime` support for HDF5

- [#15](https://github.com/p2p-ld/numpydantic/pull/15): Datetimes are supported as 
  dtype annotations for HDF5 arrays when encoded as `S32` isoformatted byte strings

#### 1.5.1 - 24-09-03 - Fix revalidation with proxy classes

Bugfix:
- [#14](https://github.com/p2p-ld/numpydantic/pull/14): Allow revalidation of proxied arrays

Tests:
- Add test module for tests against all interfaces, test for above bug

#### 1.5.0 - 24-09-02 - `str` support for HDF5

Strings in hdf5 are tricky! HDF5 doesn't have native support for unicode, 
but it can be persuaded to store data in ASCII or virtualized utf-8 under somewhat obscure conditions.

This PR uses h5py's string methods to expose string datasets (compound or not) 
via the h5proxy with the `asstr()` view method. 
This also allows us to set strings with normal python strings,
although hdf5 datasets can only be created with `bytes` or other non-unicode encodings.

Since numpydantic isn't necessarily a tool for *creating* hdf5 files 
(nobody should be doing that), but rather an interface to them, 
tests are included for reading and validating (unskip the existing string tests) 
as well as setting/getting.

```python
import h5py
import numpy as np
from pydantic import BaseModel
from numpydantic import NDArray
from typing import Any

class MyModel(BaseModel):
  array: NDArray[Any, str]

h5f = h5py.File('my_data.h5', 'w')
data = np.random.random((10,10)).astype(bytes)
_ = h5f.create_dataset('/dataset', data=data)

instance = MyModel(array=('my_data.h5', '/dataset'))
instance[0,0] = 'hey'
assert instance[0,0] == 'hey'
```

### 1.4.*

#### 1.4.1 - 24-09-02 - `len()` support and dunder method testing

It's pretty natural to want to do `len(array)` as a shorthand for `array.shape[0]`, 
but since some of the numpydantic classes are passthrough proxy objects, 
they don't implement all the dunder methods of the classes they wrap 
(though they should attempt to via `__getattr__`). 

This PR adds `__len__` to the two interfaces that are missing it, 
and adds fixtures and makes a testing module specifically for testing dunder methods 
that should be true across all interfaces. 
Previously we have had fixtures that test all of a set of dtype and shape cases for each interface,
but we haven't had a way of asserting that something should be true for all interfaces. 
There is a certain combinatoric explosion when we start testing across all interfaces, 
for all input types, for all dtype and all shape cases, 
but for now numpydantic is fast enough that this doesn't matter <3.

#### 1.4.0 - 24-09-02 - HDF5 Compound Dtype Support

HDF5 can have compound dtypes like:

```python
import numpy as np
import h5py

dtype = np.dtype([("data", "i8"), ("extra", "f8")])
data = np.zeros((10, 20), dtype=dtype)
with h5py.File('mydata.h5', "w") as h5f:
    dset = h5f.create_dataset("/dataset", data=data)

```

```python
>>> dset[0:1]
array([[(0, 0.), (0, 0.), (0, 0.), (0, 0.), (0, 0.), (0, 0.), (0, 0.),
        (0, 0.), (0, 0.), (0, 0.), (0, 0.), (0, 0.), (0, 0.), (0, 0.),
        (0, 0.), (0, 0.), (0, 0.), (0, 0.), (0, 0.), (0, 0.)]],
      dtype=[('data', '<i8'), ('extra', '<f8')])
```

Sometimes we want to split those out to separate fields like this:

```python
class MyModel(BaseModel):
    data: NDArray[Any, np.int64]
    extra: NDArray[Any, np.float64]
```

So that's what 1.4.0 allows, using an additional field in the H5ArrayPath:

```python
from numpydantic.interfaces.hdf5 import H5ArrayPath

my_model = MyModel(
    data = H5ArrayPath(file='mydata.h5', path="/dataset", field="data"),
    extra = H5ArrayPath(file='mydata.h5', path="/dataset", field="extra"),
)

# or just with tuples
my_model = MyModel(
    data = ('mydata.h5', "/dataset", "data"),
    extra = ('mydata.h5', "/dataset", "extra"),
)
```

```python
>>> my_model.data[0,0]
0
>>> my_model.data.dtype
np.dtype('int64')
```

### 1.3.*

#### 1.3.3 - 24-08-13 - Callable type annotations

Problem, when you use a numpydantic `"wrap"` validator, it gives the annotation as a `handler` function. 

So this is effectively what happens

```python
@field_validator("*", mode="wrap")
@classmethod
def cast_specified_columns(
    cls, val: Any, handler: ValidatorFunctionWrapHandler, info: ValidationInfo
) -> Any:
    # where handler is the callable here
    # so 
    # return handler(val)
    
    return NDArray[Any, Any](val)
```

where `Any, Any` is whatever you had put in there. 

So this makes it so you can use an annotation as a functional validator. it looks a little bit whacky but idk it makes sense as a PARAMETERIZED TYPE

```python
>>> from numpydantic import NDArray, Shape
>>> import numpy as np

>>> array = np.array([1,2,3], dtype=int)
>>> validated = NDArray[Shape["3"], int](array)
>>> assert validated is array
True

>>> bad_array = np.array([1,2,3,4], dtype=int)
>>> _ = NDArray[Shape["3"], int](bad_array)
    175 """
    176 Raise a ShapeError if the shape is invalid.
    177 
    178 Raises:
    179     :class:`~numpydantic.exceptions.ShapeError`
    180 """
    181 if not valid:
--> 182     raise ShapeError(
    183         f"Invalid shape! expected shape {self.shape.prepared_args}, "
    184         f"got shape {shape}"
    185     )

ShapeError: Invalid shape! expected shape ['3'], got shape (4,)

```

**Performance:**
- Don't import the pandas module if we don't have to, since we are not
  using it. This shaves ~600ms off import time.


#### 1.3.2 - 24-08-12 - Allow subclasses of dtypes

(also when using objects for dtypes, subclasses of that object are allowed to validate)

#### 1.3.1 - 24-08-12 - Allow arbitrary dtypes, pydantic models as dtypes

Previously we would only allow dtypes if we knew for sure that there was some
python base type to generate a schema with. 

That seems overly restrictive, so relax the requirements to allow
any type to be a dtype. If there are problems with serialization (we assume there will)
or handling the object in a given array framework, we leave that up to the person
who declared the model to handle :). Let people break things and have fun!

Also support the ability to use a pydantic model as the inner type, which works
as expected because pydantic already knows how to generate a schema from its own models.

Only one substantial change, and that is a `get_object_dtype` method which 
interfaces can override if there is some fancy way they have of getting 
types/items from an object array.

#### 1.3.0 - 24-08-05 - Better string dtype handling

API Changes:
- Split apart the validation methods into smaller chunks to better support
  overrides by interfaces. Customize getting and raising errors for dtype and shape,
  as well as separation of concerns between getting, validating, and raising.

Bugfix:
- [#4](https://github.com/p2p-ld/numpydantic/issues/4) - Support dtype checking
  for strings in zarr and numpy arrays

### 1.2.*

#### 1.2.3 - 24-07-31 - Vendor `nptyping`

`nptyping` vendored into `numpydantic.vendor.nptyping` - 
`nptyping` is no longer maintained, and pins `numpy<2`.
It also has many obnoxious warnings and we have to monkeypatch it
so it performs halfway decently. Since we are en-route to deprecating
usage of `nptyping` anyway, in the meantime we have just vendored it in
(it is MIT licensed, included) so that we can make those changes ourselves
and have to patch less of it. Currently the whole package is vendored with 
modifications, but will be whittled away until we have replaced it with
updated type specification system :)

Bugfix:
- [#2](https://github.com/p2p-ld/numpydantic/issues/2) - Support `numpy>=2`
- Remove deprecated numpy dtypes

CI:
- Add windows and mac tests
- Add testing with numpy>=2 and <2

DevOps:
- Make a tox file for local testing, not used in CI.

Tidying:
- Remove `monkeypatch` module! we don't need it anymore!
  everything has either been upstreamed or vendored.

#### 1.2.2 - 24-07-31

Add `datetime` map to numpy's :class:`numpy.datetime64` type

#### 1.2.1 - 24-06-27

Fix a minor bug where {class}`~numpydantic.exceptions.DtypeError` would not cause
pydantic to throw a {class}`pydantic.ValidationError` because custom validator functions
need to raise either `AssertionError` or `ValueError` - made `DtypeError` also
inherit from `ValueError` because that is also technically true.

#### 1.2.0 - 24-06-13 - Shape ranges

- Add ability to specify shapes as ranges - see [shape ranges](shape-ranges)

### 1.1.*

#### 1.1.0 - 24-05-24 - Instance Checking

https://github.com/p2p-ld/numpydantic/pull/1

Features:
- Add `__instancecheck__` method to NDArrayMeta to support `isinstance()` validation
- Add finer grained errors and parent classes for validation exceptions
- Add fast matching mode to {meth}`.Interface.match` that returns the first match without checking for duplicate matches

Bugfix:
- get all interface classes recursively, instead of just first-layer children 
- fix stubfile generation which badly handled `typing` imports.