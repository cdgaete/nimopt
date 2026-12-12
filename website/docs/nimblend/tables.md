---
title: nimblend tables
description: The long table of an array, its npz and parquet forms, the time fields of a parquet file, and the digest of a mapping of tables.
---

# nimblend tables

A long table is a mapping of column names to one-dimensional arrays of one length. The long table of an array has one label column per dimension, in the order of the array's dimensions, followed by a `value` column.

## `to_long`

`to_long(array)` returns the label column of each dimension and the value of each entry, in entry order. `from_long` reads the pair back.

| Call | Returns |
| --- | --- |
| `to_long(array)` | the label columns and the values of `array` |

`from_long(array.dims, array.coords, *to_long(array))` returns an array equal to `array`. An entry of the table is one entry of the array: an array over part of its product writes no entry for the coordinates it does not have.

```python
import numpy as np
import nimblend as nb

coords = {
    "r": nb.StoredCoord(np.array(["DE", "FR"])),
    "t": nb.StoredCoord(np.array([2030, 2040])),
}
arr = nb.from_long(
    ("r", "t"),
    coords,
    {"r": np.array(["DE", "FR"]), "t": np.array([2030, 2040])},
    np.array([5.0, 7.0]),
)
labels, values = nb.to_long(arr)
print(sorted(labels), values.tolist())
print(nb.from_long(arr.dims, arr.coords, labels, values).to_dense().tolist())
```

<!-- output -->
<details open>
<summary>Output</summary>

```text
['r', 't'] [5.0, 7.0]
[[5.0, 0.0], [0.0, 7.0]]
```

</details>
<!-- /output -->

## `write_tables` and `read_tables`

`write_tables(path, tables)` writes a mapping of table names to long tables, and `read_tables(path)` returns every table of that file or directory.

| Path | Written |
| --- | --- |
| one that ends in `.npz` | one archive, with one structured array per table |
| any other | a directory, with one `<name>.parquet` file per table, under zstd compression |

A directory that exists is replaced when it contains only parquet files, and `write_tables` raises `FileExistsError` for another entry. The directory is written beside the target under a temporary name and renamed into place, and a write that fails leaves the earlier directory in place. A table name contains letters, digits, `_`, `-` and `.` only; another name raises `ValueError`.

```python
import tempfile
from pathlib import Path

import numpy as np
import nimblend as nb

tables = {
    "r": {"member": np.array(["DE", "FR"])},
    "cost": {"r": np.array(["DE", "FR"]), "value": np.array([5.0, 7.0])},
}
with tempfile.TemporaryDirectory() as held:
    archive, folder = Path(held) / "m.npz", Path(held) / "m"
    nb.write_tables(archive, tables)
    nb.write_tables(folder, tables)
    print(sorted(entry.name for entry in Path(held).iterdir()))
    print(sorted(nb.read_tables(archive)))
    print(nb.read_tables(archive)["cost"]["value"].tolist())
    print(nb.digest(nb.read_tables(archive)) == nb.digest(nb.read_tables(folder)))
```

<!-- output -->
<details open>
<summary>Output</summary>

```text
['m', 'm.npz']
['cost', 'r']
[5.0, 7.0]
True
```

</details>
<!-- /output -->

A column of signed or unsigned integers, of float64, of bool, of unicode strings, of `datetime64` or of `timedelta64` is supported. An object column raises `TypeError`, and so does a column of another dtype. A column that is not one-dimensional, or of another length than the first column of its table, raises `ValueError`.

`read_tables` returns an integer column as int64 and a string column as a numpy unicode array. A `datetime64` or `timedelta64` column keeps the unit it was written with.

## Parquet

pyarrow writes and reads the parquet files, and it is an extra of the package:

```bash
pip install nimblend[parquet]
```

A parquet path without pyarrow raises `ImportError`, and the message contains the name of the extra. The package imports pyarrow inside the parquet code paths alone: `import nimblend` imports no pyarrow.

Arrow stores a time field as a timestamp or a duration when its unit is `s`, `ms`, `us` or `ns`. A field of any other unit, such as `D`, `h` or `m`, is stored as int64. Every datetime64 and timedelta64 field has the field metadata `nimblend.dtype` with its numpy dtype, and `read_tables` converts the field back to that dtype.

```python
import tempfile
from pathlib import Path

import numpy as np
import nimblend as nb

hours = np.array(["2030-01-01T00:00:00", "2030-01-01T01:00:00"], dtype="datetime64[s]")
days = np.array([1, 2], dtype="timedelta64[D]")
with tempfile.TemporaryDirectory() as held:
    nb.write_tables(Path(held) / "m", {"T": {"member": hours}, "lead": {"value": days}})
    back = nb.read_tables(Path(held) / "m")
print(back["T"]["member"].dtype, back["lead"]["value"].dtype)
```

<!-- output -->
<details open>
<summary>Output</summary>

```text
datetime64[s] timedelta64[D]
```

</details>
<!-- /output -->

## `digest`

`digest(tables, document=None)` returns the SHA-256 hex digest of a mapping of long tables, and of a document when one is given. The input bytes of the tables are, in order: a number that identifies the encoding, then each table in ascending name order with its name, its column count and its entry count, then each column in column order with its name, a type tag and its values.

| Column dtype | Type tag | Values |
| --- | --- | --- |
| integer | `int` | int64, little-endian |
| float | `float` | float64, little-endian, with `-0.0` written as `0.0` and every NaN written as one NaN |
| bool | `bool` | one byte each |
| unicode | `str` | per value, its UTF-8 byte count as uint64 and its UTF-8 bytes |
| `datetime64`, `timedelta64` | `datetime64[<unit>]`, `timedelta64[<unit>]` | int64, little-endian |

The digest therefore depends on neither the file a table was read from nor the itemsize of a unicode column: the npz form and the parquet form of one mapping give one digest. An object column raises `TypeError`.

```python raises=TypeError
import numpy as np
import nimblend as nb

nb.digest({"r": {"member": np.array(["a"], dtype=object)}})
```

<!-- output -->
<details open>
<summary>Raises TypeError</summary>

```text
TypeError: field 'member' of table 'r' has dtype object; pass a field of integer, float, bool, unicode, datetime64 or timedelta64
```

</details>
<!-- /output -->

`document` is a JSON-compatible mapping or `None`. Its text is the canonical JSON of the mapping: `json.dumps` with `sort_keys=True`, `separators=(",", ":")`, `allow_nan=True` and `ensure_ascii=False`, with each numpy scalar replaced by its Python value, a float zero written `0.0` and a tuple written as a list. With a document, `text` is that JSON, and the result is `sha256(text + digest(tables))` in hexadecimal. Without a document, the result is the digest of the tables alone.

```python
import numpy as np
import nimblend as nb

tables = {"r": {"member": np.array(["DE", "FR"])}}
print(nb.digest(tables, document={"name": "m", "bounds": (0, 10)}))
print(nb.digest(tables, document={"bounds": [0, 10], "name": "m"}))
print(nb.digest(tables, document={"name": "m", "bounds": (np.int64(0), 10)}))
print(nb.digest(tables, document={"x": -0.0}) == nb.digest(tables, document={"x": 0.0}))
```

<!-- output -->
<details open>
<summary>Output</summary>

```text
0ae44df782f01b8f929acdd189f977aef20a669e07cdf7d84428ab4e7e897976
0ae44df782f01b8f929acdd189f977aef20a669e07cdf7d84428ab4e7e897976
0ae44df782f01b8f929acdd189f977aef20a669e07cdf7d84428ab4e7e897976
True
```

</details>
<!-- /output -->

A `document` that is not a mapping raises `TypeError`.

```python raises=TypeError
import numpy as np
import nimblend as nb

nb.digest({"r": {"member": np.array(["DE", "FR"])}}, document=[1, 2])
```

<!-- output -->
<details open>
<summary>Raises TypeError</summary>

```text
TypeError: document is of type list; pass a mapping or None
```

</details>
<!-- /output -->

A key of a document that is not a string raises `TypeError`.

```python raises=TypeError
import numpy as np
import nimblend as nb

nb.digest({"r": {"member": np.array(["DE"])}}, document={1: "a"})
```

<!-- output -->
<details open>
<summary>Raises TypeError</summary>

```text
TypeError: document key 1 is not a string; pass a key of type str
```

</details>
<!-- /output -->

A value of a document that `json.dumps` does not write raises `TypeError`.

```python raises=TypeError
import numpy as np
import nimblend as nb

nb.digest({"r": {"member": np.array(["DE"])}}, document={"members": {"DE"}})
```

<!-- output -->
<details open>
<summary>Raises TypeError</summary>

```text
TypeError: document value of type set is not JSON-compatible; pass a value json.dumps writes
```

</details>
<!-- /output -->

