"""Tests for Pydantic strict mode support on NDArray and NDArraySchema."""

from datetime import datetime
from typing import Annotated
from typing import Literal as L

import h5py
import numpy as np
import pytest
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    Strict,
    TypeAdapter,
    ValidationError,
    validate_call,
)

from numpydantic import NDArray, NDArraySchema, Shape
from numpydantic.interface.hdf5 import H5ArrayPath


class SubItem(BaseModel):
    x: int


class TimestampItem(BaseModel):
    dt: datetime


class NestedArrayItem(BaseModel):
    arr: NDArray[Shape[L[2]], int]


def test_strict_model():
    """With a model in strict mode, scalars and sequences are not coerced."""

    class MyModel(BaseModel):
        array: NDArray
        model_config = ConfigDict(strict=True)

    with pytest.raises(ValidationError):
        MyModel(array=0)

    with pytest.raises(ValidationError):
        MyModel(array=[1, 2, 3])

    with pytest.raises(ValidationError):
        MyModel(array=(1, 2, 3))

    with pytest.raises(ValidationError):
        MyModel(array=np.int64(0))

    arr = np.array([1, 2, 3])
    model = MyModel(array=arr)
    assert np.array_equal(model.array, arr)


def test_strict_annotation():
    """With Strict() annotation at a field level, scalars and lists are not coerced."""
    adapter = TypeAdapter(Annotated[NDArray, Strict()])

    with pytest.raises(ValidationError):
        adapter.validate_python(0)

    with pytest.raises(ValidationError):
        adapter.validate_python([1, 2, 3])

    arr = np.zeros((2, 3), dtype=float)
    assert np.array_equal(adapter.validate_python(arr), arr)


def test_strict_field():
    """Field(strict=True) rejects coercion while keeping lax sibling fields."""

    class MyModel(BaseModel):
        strict_array: NDArray[Shape[L[2]], int] = Field(strict=True)
        lax_array: NDArray[Shape[L[2]], int]

    with pytest.raises(ValidationError):
        MyModel(strict_array=[1, 2], lax_array=[1, 2])

    with pytest.raises(ValidationError):
        MyModel(strict_array=0, lax_array=[1, 2])

    model = MyModel(strict_array=np.array([1, 2]), lax_array=[3, 4])
    assert np.array_equal(model.strict_array, np.array([1, 2]))
    assert np.array_equal(model.lax_array, np.array([3, 4]))

    class OverrideModel(BaseModel):
        model_config = ConfigDict(strict=True)
        lax_field: NDArray[Shape[L[2]], int] = Field(strict=False)
        lax_annotated: Annotated[NDArray[Shape[L[2]], int], Strict(False)]
        strict_field: NDArray[Shape[L[2]], int]

    overridden = OverrideModel(
        lax_field=[1, 2],
        lax_annotated=[3, 4],
        strict_field=np.array([5, 6]),
    )
    assert np.array_equal(overridden.lax_field, np.array([1, 2]))
    assert np.array_equal(overridden.lax_annotated, np.array([3, 4]))
    assert np.array_equal(overridden.strict_field, np.array([5, 6]))

    with pytest.raises(ValidationError):
        OverrideModel(
            lax_field=[1, 2],
            lax_annotated=[3, 4],
            strict_field=[5, 6],
        )


def test_strict_validate_call():
    """@validate_call respects ConfigDict(strict=True) and Strict() annotations."""

    @validate_call(config=ConfigDict(strict=True))
    def fn_config(bar: NDArray) -> np.ndarray:
        return bar

    @validate_call
    def fn_annotated(bar: Annotated[NDArray, Strict()]) -> np.ndarray:
        return bar

    @validate_call
    def fn_lax(bar: NDArray) -> np.ndarray:
        return bar

    for fn in (fn_config, fn_annotated):
        with pytest.raises(ValidationError):
            fn(0)
        with pytest.raises(ValidationError):
            fn([1, 2, 3])
        arr = np.array([1, 2, 3])
        assert np.array_equal(fn(arr), arr)

    assert np.array_equal(fn_lax(0), np.array(0))


def test_strict_validate_python_flag():
    """TypeAdapter.validate_python(..., strict=True) rejects scalars and lists."""
    adapter = TypeAdapter(NDArray[Shape[L[2]], int])

    with pytest.raises(ValidationError):
        adapter.validate_python([1, 2], strict=True)

    with pytest.raises(ValidationError):
        adapter.validate_python(0, strict=True)

    assert np.array_equal(
        adapter.validate_python(np.array([1, 2]), strict=True), np.array([1, 2])
    )
    assert np.array_equal(
        adapter.validate_python([1, 2], strict=False), np.array([1, 2])
    )


def test_strict_ndarray_schema():
    """NDArraySchema supports Strict(), Field(strict=True), and ConfigDict."""
    adapter = TypeAdapter(
        Annotated[np.ndarray, NDArraySchema(Shape[L[2]], int), Strict()]
    )
    with pytest.raises(ValidationError):
        adapter.validate_python(0)
    with pytest.raises(ValidationError):
        adapter.validate_python([1, 2])
    assert np.array_equal(adapter.validate_python(np.array([1, 2])), np.array([1, 2]))

    class MyModel(BaseModel):
        model_config = ConfigDict(strict=True)
        array: Annotated[np.ndarray, NDArraySchema(Shape[L[2]], int)]

    with pytest.raises(ValidationError):
        MyModel(array=[1, 2])
    assert np.array_equal(MyModel(array=np.array([1, 2])).array, np.array([1, 2]))


def test_strict_json_validation():
    """Strict mode allows JSON arrays and roundtrip dicts, but rejects JSON scalars."""

    class MyModel(BaseModel):
        model_config = ConfigDict(strict=True)
        array: NDArray[Shape[L[2]], int]

    with pytest.raises(ValidationError):
        MyModel.model_validate_json('{"array": 0}')

    with pytest.raises(ValidationError):
        MyModel.model_validate_json('{"array": "hello"}')

    from_list = MyModel.model_validate_json('{"array": [1, 2]}')
    assert np.array_equal(from_list.array, np.array([1, 2]))

    dumped = from_list.model_dump_json(round_trip=True)
    from_rt = MyModel.model_validate_json(dumped)
    assert np.array_equal(from_rt.array, np.array([1, 2]))

    # Serialized round-trip dicts are rejected in strict Python mode
    dumped_dict = from_list.model_dump(mode="json", round_trip=True)
    with pytest.raises(ValidationError):
        MyModel.model_validate(dumped_dict)


def test_strict_json_schema():
    """Strict annotations produce the same JSON schema as non-strict annotations."""

    class LaxModel(BaseModel):
        array: NDArray[Shape[L[2]], int]

    class StrictModel(BaseModel):
        model_config = ConfigDict(strict=True)
        array: Annotated[NDArray[Shape[L[2]], int], Strict()]

    lax_schema = LaxModel.model_json_schema()
    strict_schema = StrictModel.model_json_schema()
    del lax_schema["title"]
    del strict_schema["title"]
    assert lax_schema == strict_schema


def test_strict_union_disambiguation():
    """Strict mode avoids coercing an int into NDArray inside a union."""

    class MyModel(BaseModel):
        model_config = ConfigDict(strict=True)
        value: NDArray[Shape[int], int] | int

    assert MyModel(value=5).value == 5
    arr = np.array([1, 2, 3])
    assert np.array_equal(MyModel(value=arr).value, arr)


def test_strict_model_dtype_dict_coercion():
    """In strict Python mode, arrays of dicts are not coerced into BaseModels."""

    class MyModel(BaseModel):
        model_config = ConfigDict(strict=True)
        items: NDArray[Shape[L[2]], SubItem]

    with pytest.raises(ValidationError):
        MyModel(items=np.array([{"x": 1}, {"x": 2}]))

    valid = MyModel(items=np.array([SubItem(x=1), SubItem(x=2)]))
    assert valid.items[0] == SubItem(x=1)

    # JSON roundtrip still works in strict mode, while rejecting non-strict field values
    from_json = MyModel.model_validate_json('{"items": [{"x": 1}, {"x": 2}]}')
    assert from_json.items[0] == SubItem(x=1)
    with pytest.raises(ValidationError):
        MyModel.model_validate_json('{"items": [{"x": "1"}, {"x": 2}]}')

    # JSON strict mode preserves JSON parsing for types like datetime and nested NDArray
    class TimestampModel(BaseModel):
        model_config = ConfigDict(strict=True)
        items: NDArray[Shape[L[1]], TimestampItem]

    ts = TimestampModel.model_validate_json(
        '{"items": [{"dt": "2025-01-01T00:00:00"}]}'
    )
    assert ts.items[0] == TimestampItem(dt=datetime(2025, 1, 1, 0, 0))
    with pytest.raises(ValidationError):
        TimestampModel.model_validate_json('{"items": [{"dt": 12345}]}')

    class NestedModel(BaseModel):
        model_config = ConfigDict(strict=True)
        items: NDArray[Shape[L[1]], NestedArrayItem]

    nested = NestedModel.model_validate_json('{"items": [{"arr": [1, 2]}]}')
    assert np.array_equal(nested.items[0].arr, np.array([1, 2]))
    with pytest.raises(ValidationError):
        NestedModel.model_validate_json('{"items": [{"arr": 0}]}')


def test_strict_hdf5_interface(tmp_path):
    """HDF5 interface still validates in strict mode."""

    class MyModel(BaseModel):
        model_config = ConfigDict(strict=True)
        array: NDArray[Shape[L[2], L[2]], int]

    h5_path = tmp_path / "test.h5"
    with h5py.File(h5_path, "w") as h5f:
        h5f.create_dataset("/data", data=np.zeros((2, 2), dtype=int))
    assert MyModel(array=H5ArrayPath(file=h5_path, path="/data")).array.shape == (2, 2)
