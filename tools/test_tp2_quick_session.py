"""Offline session checks. For the full build set SPEEDBENCH_CHECKOUT,
DS41_FAST_CHECKOUT and TP2_TOKENIZER to the same paths as the CLI.
"""
from contextlib import redirect_stderr
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import tp2_quick_session as session


class QuickSession(unittest.TestCase):
    def test_only_four_warmups_in_order(self):
        messages = [[{"role": "user", "content": f"warmup {i}\ntext"}] for i in range(4)]
        bodies = [json.loads(line) for line in session.requests(messages).splitlines()]
        self.assertEqual([b["messages"] for b in bodies], messages)
        self.assertEqual([b["max_tokens"] for b in bodies], [64, 64, 64, 1])
        for body in bodies:
            self.assertEqual(body["temperature"], 0)
            self.assertEqual(body["chat_template_kwargs"], {"reasoning_effort": "low"})
            self.assertTrue(body["stream"])
        for wrong in (messages[:-1], messages + messages[:1]):
            with self.assertRaises(ValueError):
                session.requests(wrong)

    def test_any_changed_dependency_fails_before_build_or_import(self):
        # Stand in for the other verified inputs. Exercise the actual digest
        # check on each selected file, including the dynamically loaded builder.
        verified = session.quick.verified
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("speedbench/run.py", *session.FILES, "tokenizer.json"):
                target = root / name
                target.parent.mkdir(exist_ok=True)
                target.write_bytes(b"raise AssertionError('unchecked source')\n")

                def read(path, expected):
                    return verified(path, expected) if path == target else b""

                with self.subTest(name=name), patch.object(session.quick, "quick_prompts"), \
                        patch.object(session.quick, "verified", side_effect=read), \
                        patch.object(session.subprocess, "run") as run:
                    with self.assertRaisesRegex(ValueError, "SHA256"):
                        session.generate(root, root, root / "tokenizer.json")
                    run.assert_not_called()

    def test_changed_prompt_set_rejected_before_loading_client(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(session.subprocess, "run") as run:
            root = Path(tmp)
            (root / "prompts").mkdir()
            (root / "prompts/speedbench-v1.json").write_bytes(b"{}")
            with self.assertRaisesRegex(ValueError, "SHA256"):
                session.generate(root, root, root)
            run.assert_not_called()

    def test_cli_preserves_existing_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "existing.ids"
            path.write_bytes(b"unchanged")
            args = ["session", "--speedbench", tmp, "--ds41-fast", tmp, "--tokenizer", tmp, "--output", str(path)]
            with patch.object(sys, "argv", args), redirect_stderr(io.StringIO()), \
                    patch.object(session, "generate") as generate, self.assertRaises(SystemExit):
                session.main()
            generate.assert_not_called()
            self.assertEqual(path.read_bytes(), b"unchanged")

    @unittest.skipUnless(all(os.getenv(k) for k in ("SPEEDBENCH_CHECKOUT", "DS41_FAST_CHECKOUT", "TP2_TOKENIZER")),
                         "requires pinned Quick, v0.19.0 frontend and tokenizer fixtures")
    def test_pinned_public_session(self):
        data = session.generate(Path(os.environ["SPEEDBENCH_CHECKOUT"]),
                                Path(os.environ["DS41_FAST_CHECKOUT"]) / "front",
                                Path(os.environ["TP2_TOKENIZER"]))
        rows = session.quick.labeled_prompts(data)
        self.assertEqual([k for k, _ in rows], ["warm0", "warm1", "warm2", "long"])
        self.assertEqual([len(ids) for _, ids in rows], [42, 43, 3403, 8266])
        self.assertEqual(session.quick.input_fnv64(rows), "32483392bbe67a0c")
        self.assertEqual(hashlib.sha256(data).hexdigest(), session.SESSION_SHA)
        self.assertEqual(data, "".join(k + "|" + ",".join(map(str, ids)) + "\n" for k, ids in rows).encode("ascii"))


if __name__ == "__main__":
    unittest.main()
