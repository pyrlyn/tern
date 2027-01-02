"""Writes the `.tern` weight file, versions 1 and 2. docs/tern-format.md describes the layout and
`src/model.zig` reads it.
"""

import json
import struct
from pathlib import Path

import numpy as np

PAGE = 16384
# Parts of an expert slab start on this, enough for every element type a kernel reads.
PART_ALIGN = 16
MAGIC = {1: b"TERN0001", 2: b"TERN0002"}
ENTRY = {
    1: struct.Struct("<48sQQIII4x"),  # name, offset, nbytes, rows, cols, dtype
    2: struct.Struct("<48sQQIIIIQ"),  # the same, then experts, stride
}
DT_U32, DT_F16, DT_F32 = 0, 1, 2
DT_AFFINE4_G32, DT_AFFINE4_G64, DT_Q8_0, DT_Q4_K, DT_Q6_K, DT_IQ2_XXS, DT_Q2_0_G64 = range(3, 10)

# (name, dtype, array): the first axis of the array is the rows. In an expert slab the first axis
# is the expert and the second the rows.
Part = tuple[str, int, np.ndarray]


def align(n: int, to: int) -> int:
    return -(-n // to) * to


def write(
    out: Path,
    version: int,
    tensors: list[Part],
    aliases: list[tuple[str, str]],
    description: dict | None = None,
    slabs: list[list[Part]] | None = None,
) -> tuple[int, int]:
    """Writes the file and returns the number of entries and the file size.

    `tensors` are stored in the order given, each on its own page. `aliases` are (name, target)
    pairs that share the bytes of a tensor. Version 2 also takes the model `description` and one
    list of parts for each MoE layer in `slabs`: the parts of one expert are stored back to back in
    the order given, and the slabs come after all fixed tensors.
    """
    slabs = slabs or []
    entry = ENTRY[version]
    tail = b""
    if version == 1:
        assert not slabs, "version 1 has no expert slabs"
    else:
        assert description, "version 2 needs a model description"
        text = json.dumps(description, separators=(",", ":")).encode()
        tail = struct.pack("<Q", len(text)) + text

    count = len(tensors) + len(aliases) + sum(len(parts) for parts in slabs)
    offset = align(len(MAGIC[version]) + 8 + entry.size * count + len(tail), PAGE)
    table: dict[str, tuple] = {}
    data: list[tuple[int, np.ndarray]] = []

    def add(name: str, *fields: int) -> None:
        assert name not in table, f"{name}: stored twice"
        # The reader takes the name up to its first zero byte, which may be the end of the field.
        assert len(name.encode()) <= 48, f"{name}: longer than 48 bytes"
        table[name] = fields

    for name, dtype, arr in tensors:
        rows = arr.shape[0]
        add(name, offset, arr.nbytes, rows, arr.size // rows, dtype, 0, 0)
        data.append((offset, arr))
        offset += align(arr.nbytes, PAGE)
    for name, target in aliases:
        add(name, *table[target])
    for parts in slabs:
        experts = parts[0][2].shape[0]
        at, places = 0, []
        for name, dtype, arr in parts:
            assert arr.shape[0] == experts, f"{name}: {arr.shape[0]} experts, not {experts}"
            places.append(at)
            at = align(at + arr[0].nbytes, PART_ALIGN)
        stride = align(at, PAGE)
        for (name, dtype, arr), place in zip(parts, places):
            rows = arr.shape[1]
            add(name, offset + place, arr[0].nbytes, rows, arr[0].size // rows, dtype, experts, stride)
            data += [(offset + place + e * stride, arr[e]) for e in range(experts)]
        offset += experts * stride

    out.parent.mkdir(parents=True, exist_ok=True)
    fields = 5 if version == 1 else 7
    with open(out, "wb") as f:
        f.write(MAGIC[version] + struct.pack("<II", count, PAGE))
        for name, values in table.items():
            f.write(entry.pack(name.encode(), *values[:fields]))
        f.write(tail)
        for at, arr in data:
            f.seek(at)
            f.write(np.ascontiguousarray(arr).tobytes())
        f.truncate(offset)
    return count, offset
