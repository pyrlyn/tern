"""Check the `.tern` writer and the converter on small made-up tensors, without a model.

Run: python -m unittest discover tools
"""

import contextlib
import io
import json
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import convert
import tern_format as tf


def read(path: Path) -> tuple[int, dict[str, tuple], dict | None, bytes]:
    """Version, entries by name, model description and the whole file, by the documented layout."""
    raw = path.read_bytes()
    version = {b"TERN0001": 1, b"TERN0002": 2}[raw[:8]]
    count, page = struct.unpack_from("<II", raw, 8)
    assert page == 16384
    fmt, size = ("<48sQQIII4x", 80) if version == 1 else ("<48sQQIIIIQ", 88)
    entries = {}
    for i in range(count):
        name, *rest = struct.unpack_from(fmt, raw, 16 + i * size)
        entries[name.rstrip(b"\0").decode()] = tuple(rest) + ((0, 0) if version == 1 else ())
    if version == 1:
        return version, entries, None, raw
    at = 16 + count * size
    (n,) = struct.unpack_from("<Q", raw, at)
    return version, entries, json.loads(raw[at + 8 : at + 8 + n]), raw


def write_model(root: Path, bits: int) -> None:
    """A two-layer MLX model directory with the tensor names the converter reads."""
    rng = np.random.default_rng(1)
    group = {2: 128, 4: 64}[bits]
    tensors: dict[str, np.ndarray] = {}

    def matrix(name: str, rows: int) -> None:
        scales = rng.uniform(0.1, 1, (rows, 2)).astype(np.float16)
        tensors[f"{name}.weight"] = rng.integers(0, 2**32, (rows, 2 * group * bits // 32), dtype=np.uint32)
        tensors[f"{name}.scales"] = scales
        tensors[f"{name}.biases"] = -scales

    def vector(name: str) -> None:
        tensors[name] = rng.uniform(-1, 1, 8).astype(np.float16)

    matrix("model.embed_tokens", 32)
    vector("model.norm.weight")
    for i in range(2):
        layer = f"model.layers.{i}"
        vector(f"{layer}.input_layernorm.weight")
        vector(f"{layer}.post_attention_layernorm.weight")
        for part in ("gate", "up", "down"):
            matrix(f"{layer}.mlp.{part}_proj", 4)
    attn = "model.layers.0.linear_attn"
    for part in ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "out_proj"):
        matrix(f"{attn}.{part}", 4)
    tensors[f"{attn}.conv1d.weight"] = rng.uniform(-1, 1, (8, 4, 1)).astype(np.float16)
    vector(f"{attn}.A_log")
    vector(f"{attn}.dt_bias")
    vector(f"{attn}.norm.weight")
    attn = "model.layers.1.self_attn"
    for part in "qkvo":
        matrix(f"{attn}.{part}_proj", 4)
    vector(f"{attn}.q_norm.weight")
    vector(f"{attn}.k_norm.weight")

    header, body = {}, b""
    for name, arr in tensors.items():
        raw = arr.tobytes()
        dtype = {np.dtype(np.uint32): "U32", np.dtype(np.float16): "F16"}[arr.dtype]
        header[f"language_model.{name}"] = {
            "dtype": dtype,
            "shape": list(arr.shape),
            "data_offsets": [len(body), len(body) + len(raw)],
        }
        body += raw
    text = json.dumps(header).encode()
    (root / "model.safetensors").write_bytes(struct.pack("<Q", len(text)) + text + body)
    (root / "config.json").write_text(
        json.dumps(
            {
                "quantization": {"bits": bits, "group_size": group},
                "eos_token_id": 5,
                "tie_word_embeddings": True,
                "text_config": {
                    "model_type": "tiny",
                    "hidden_size": 8,
                    "intermediate_size": 16,
                    "vocab_size": 32,
                    "layer_types": ["linear_attention", "full_attention"],
                },
            }
        )
    )


class WriterTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name) / "m.tern"

    def test_expert_parts_are_contiguous_and_slabs_are_page_aligned(self):
        experts = 3
        # 20 and 6 bytes per expert, so the second and third part need padding to 16.
        gate = np.arange(experts * 5, dtype=np.uint32).reshape(experts, 1, 5)
        scale = np.arange(experts * 3, dtype=np.float16).reshape(experts, 1, 3)
        down = np.arange(experts * 5000, dtype=np.uint32).reshape(experts, 2, 2500) + 100
        parts = [("L0.gate_up.w", tf.DT_AFFINE4_G64, gate), ("L0.gate_up.s", tf.DT_F16, scale)]
        parts.append(("L0.down.w", tf.DT_AFFINE4_G64, down))
        second = [("L1.gate_up.w", tf.DT_U32, gate)]
        fixed = [("embed.w", tf.DT_U32, np.ones((2, 4), np.uint32))]
        count, size = tf.write(self.out, 2, fixed, [], {"layers": []}, [parts, second])
        version, entries, _, raw = read(self.out)
        self.assertEqual((version, count, len(entries), size), (2, 5, 5, len(raw)))

        start = entries["L0.gate_up.w"][0]
        stride = 2 * tf.PAGE  # 20 KB of data in every slab
        self.assertEqual(entries["L0.gate_up.w"], (start, 20, 1, 5, tf.DT_AFFINE4_G64, experts, stride))
        self.assertEqual(entries["L0.gate_up.s"], (start + 32, 6, 1, 3, tf.DT_F16, experts, stride))
        self.assertEqual(entries["L0.down.w"], (start + 48, 20000, 2, 2500, tf.DT_AFFINE4_G64, experts, stride))
        # Fixed tensors first, then the slabs of one layer after those of the other.
        self.assertLess(entries["embed.w"][0], start)
        self.assertEqual(entries["L1.gate_up.w"][0], start + experts * stride)
        for name, _, arr in parts:
            at, nbytes, _, _, _, _, step = entries[name]
            for e in range(experts):
                self.assertEqual((start + e * step) % tf.PAGE, 0)
                self.assertEqual(raw[at + e * step :][:nbytes], arr[e].tobytes(), f"{name} expert {e}")

    def test_wrong_input_is_refused(self):
        one = np.ones((2, 1, 4), np.uint32)
        cases = {
            "slabs in version 1": (1, [], None, [[("a", tf.DT_U32, one)]]),
            "no description": (2, [], None, []),
            "different expert counts": (2, [], {"a": 1}, [[("a", tf.DT_U32, one), ("b", tf.DT_U32, one[:1])]]),
            "a name twice": (2, [("a", tf.DT_U32, one[0])] * 2, {"a": 1}, []),
            "a long name": (2, [("a" * 49, tf.DT_U32, one[0])], {"a": 1}, []),
        }
        for what, (version, tensors, description, slabs) in cases.items():
            with self.subTest(what), self.assertRaises(AssertionError):
                tf.write(self.out, version, tensors, [], description, slabs)


class ConverterTest(unittest.TestCase):
    def convert(self, root: Path, *options: str) -> Path:
        out = root / f"m{len(options)}.tern"
        argv = ["convert.py", "--src", str(root), "--out", str(out), *options]
        with patch("sys.argv", argv), contextlib.redirect_stdout(io.StringIO()):
            convert.main()
        return out

    def test_both_versions_hold_the_same_tensors(self):
        for bits in (2, 4):
            with self.subTest(bits=bits), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                write_model(root, bits)
                v1, old, _, old_raw = read(self.convert(root))
                v2, new, description, new_raw = read(self.convert(root, "--format", "2"))
                self.assertEqual((v1, v2), (1, 2))
                self.assertEqual(list(old), list(new))
                self.assertEqual(new["head.w"], new["embed.w"])
                for name, entry in old.items():
                    at, nbytes = entry[:2]
                    self.assertEqual(entry[1:], new[name][1:], name)
                    self.assertEqual(at % tf.PAGE, 0)
                    self.assertEqual(old_raw[at:][:nbytes], new_raw[new[name][0] :][:nbytes], name)
                self.assertEqual(
                    description,
                    {
                        "architecture": "tiny",
                        "hidden": 8,
                        "inter": 16,
                        "vocab": 32,
                        "layers": [{"kind": "linear_attention"}, {"kind": "full_attention"}],
                        "eos_tokens": [5],
                    },
                )


if __name__ == "__main__":
    unittest.main()
