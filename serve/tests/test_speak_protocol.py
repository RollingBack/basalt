"""ProcessEngine.speak over a fake SPEAK engine: A chunks then DONE."""
from __future__ import annotations

import base64
import json
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from serve.engine.process import ProcessEngine

FAKE = r'''
import base64, json, sys
def say(text):
    sys.stdout.write(text + "\n")
    sys.stdout.flush()
say("INFO engine=fake speech=1")
say("READY 4096 stop")
rd = sys.stdin.buffer
seen_path = sys.argv[1]
while True:
    head = rd.readline()
    if not head or head.startswith(b"QUIT"):
        break
    line = head.decode()
    if line.startswith("SPEAK "):
        parts = line.split()
        nbytes = int(parts[-1])
        body = rd.read(nbytes)
        with open(seen_path, "ab") as seen:
            seen.write(head + body + b"|")
        obj = json.loads(body.decode("utf-8"))
        pcm = b"\x01\x00" * 8   # 8 samples of near-silence
        say("A 8 " + base64.b64encode(pcm).decode("ascii"))
        say("DONE %d 0 0.0 1.0 length 0 0 0 0 0 0 0 0.0 0 0 0 0.0" % int(obj.get("max_frames") or 1))
    elif line.startswith("STOP"):
        pass
'''


class SpeakProtocol(unittest.TestCase):
    def test_speak_yields_pcm_chunks_then_done(self):
        d = tempfile.mkdtemp()
        self.addCleanup(lambda: __import__("shutil").rmtree(d, ignore_errors=True))
        script = Path(d) / "fake_engine.py"
        script.write_text(FAKE, encoding="utf-8")
        seen = Path(d) / "seen.bin"
        real = subprocess.Popen
        with mock.patch.object(subprocess, "Popen", lambda cmd, **kw: real(
                [sys.executable, str(script), str(seen), *cmd[1:]], **kw)):
            engine = ProcessEngine("basalt", [])
        self.addCleanup(engine.close)
        self.assertEqual(engine.info.get("speech"), 1)
        chunks = [c for c in engine.speak({"text": "<|speaker:0|> hi", "max_frames": 16}, max_frames=16,
                                          cancel=threading.Event()) if c is not None]
        self.assertEqual(chunks, [b"\x01\x00" * 8])
        self.assertEqual(engine.last.get("finish"), "length")
        raw = seen.read_bytes()
        self.assertIn(b"SPEAK 16 ", raw)
        self.assertIn(b'"text":"<|speaker:0|> hi"', raw)
