"""Check the comparison driver's correctness verdict without loading models."""

import io
import json
from contextlib import redirect_stdout
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import compare


class CompareTest(unittest.TestCase):
    def test_llama_output_must_equal_the_entire_reference(self):
        reference = "réponse"
        for output, expected in ((reference, True), (reference + "!", False), (reference[:-1], False)):
            with self.subTest(output=output), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                (root / "results").mkdir()
                (root / "results" / "mlx.json").write_text(
                    json.dumps({"prompts": {"sample": {"tokens": [1], "text": reference}}})
                )
                report = root / "report.json"

                def run(command, **_kwargs):
                    Path(command[-1]).write_text(json.dumps({"prompts": {"sample": {
                        "decode_tps": 1, "prefill_tps": 1, "ttft_s": 1, "matches_mlx": True,
                        "tokens": [1], "text": output, "mlx_chars": len(reference),
                        "same_chars_as_mlx": min(len(output), len(reference)),
                    }}}))

                args = ["compare.py", "--rounds", "1", "--prompts", "sample", "--out", str(report)]
                with patch.object(compare, "ROOT", root), patch.object(compare.sys, "argv", args), \
                        patch.object(compare.subprocess, "run", side_effect=run), redirect_stdout(io.StringIO()):
                    compare.main()

                self.assertIs(json.loads(report.read_text())["prompts"]["sample"]["llama.cpp"]["text_equals_mlx"], expected)


if __name__ == "__main__":
    unittest.main()
