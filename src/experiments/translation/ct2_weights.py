"""Read and write CTranslate2 ``model.bin`` files (format version 6) as dicts of numpy arrays.

Lets us load MIT's Sugoi V4 weights (stored only in CTranslate2 format) into PyTorch for fine-tuning,
and write the fine-tuned weights back so MIT's pipeline can run them unchanged.
"""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np

# CTranslate2 DataType enum (include/ctranslate2/types.h)
DTYPES = {0: np.float32, 1: np.int8, 2: np.int16, 3: np.int32, 4: np.float16}
DTYPE_IDS = {np.dtype(v): k for k, v in DTYPES.items()}


def _read_string(f):
    (n,) = struct.unpack("<H", f.read(2))
    return f.read(n)[:-1].decode("utf-8")


def _write_string(f, s):
    data = s.encode("utf-8") + b"\0"
    f.write(struct.pack("<H", len(data)))
    f.write(data)


def read_model(path: str | Path):
    with open(path, "rb") as f:
        (version,) = struct.unpack("<I", f.read(4))
        spec = _read_string(f)
        (revision,) = struct.unpack("<I", f.read(4))
        (count,) = struct.unpack("<I", f.read(4))
        variables = {}
        for _ in range(count):
            name = _read_string(f)
            (rank,) = struct.unpack("<B", f.read(1))
            dims = struct.unpack(f"<{rank}I", f.read(4 * rank)) if rank else ()
            (dtype_id,) = struct.unpack("<B", f.read(1))
            (nbytes,) = struct.unpack("<I", f.read(4))
            data = np.frombuffer(f.read(nbytes), dtype=DTYPES[dtype_id]).reshape(dims)
            variables[name] = data
        (n_alias,) = struct.unpack("<I", f.read(4))
        aliases = {}
        for _ in range(n_alias):
            alias = _read_string(f)
            aliases[alias] = _read_string(f)
        rest = f.read()
    return {"version": version, "spec": spec, "revision": revision, "variables": variables,
            "aliases": aliases, "trailer": rest}


def write_model(path: str | Path, model: dict):
    with open(path, "wb") as f:
        f.write(struct.pack("<I", model["version"]))
        _write_string(f, model["spec"])
        f.write(struct.pack("<I", model["revision"]))
        f.write(struct.pack("<I", len(model["variables"])))
        for name, array in model["variables"].items():
            shape = np.shape(array)  # ascontiguousarray would turn 0-d scalars into 1-d arrays
            array = np.ascontiguousarray(array)
            _write_string(f, name)
            f.write(struct.pack("<B", len(shape)))
            if shape:
                f.write(struct.pack(f"<{len(shape)}I", *shape))
            f.write(struct.pack("<B", DTYPE_IDS[array.dtype]))
            data = array.tobytes()
            f.write(struct.pack("<I", len(data)))
            f.write(data)
        f.write(struct.pack("<I", len(model["aliases"])))
        for alias, target in model["aliases"].items():
            _write_string(f, alias)
            _write_string(f, target)
        f.write(model.get("trailer", b""))
