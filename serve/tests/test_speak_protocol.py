"""ProcessEngine.speak over a fake SPEAK engine: id-tagged SA chunks then SDONE (concurrent-safe)."""
from __future__ import annotations

import base64
import json
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from serve.engine.process import ProcessEngine

FAKE = r'''
import base64, json, sys, threading
def say(text):
    sys.stdout.write(text + "\n")
    sys.stdout.flush()
say("INFO engine=fake speech=1")
say("READY 4096 stop")
rd = sys.stdin.buffer
seen_path = sys.argv[1]
lock = threading.Lock()
held = []

def respond(rid, obj, delay=0.0):
    if delay:
        time.sleep(delay)
    with lock:
        pcm = b"\x01\x00" * 8 if rid % 2 else b"\x02\x00" * 8
        say("SA %s 8 %s" % (rid, base64.b64encode(pcm).decode("ascii")))
        say("SDONE %s %d 0 0.0 1.0 length 0 0 0 0 0 0 0 0.0 0 0 0 0.0" % (rid, int(obj.get("max_frames") or 1)))

def go(rid, obj):
    with lock:
        ready = len(held) >= 2
    if not ready:
        time.sleep(0.2)
    respond(rid, obj)

import time
while True:
    head = rd.readline()
    if not head or head.startswith(b"QUIT"):
        break
    line = head.decode()
    if line.startswith("SPEAK "):
        parts = line.split()
        rid = int(next(p.split("=", 1)[1] for p in parts if p.startswith("id=")))
        nbytes = int(parts[-1])
        body = rd.read(nbytes)
        with open(seen_path, "ab") as seen:
            seen.write(head + body + b"|")
        obj = json.loads(body.decode("utf-8"))
        with lock:
            held.append((rid, obj))
            both = len(held) >= 2
        if both:
            items = list(held)
            held.clear()
            # Interleave the two replies: id order reversed on purpose.
            for r, o in items:
                pcm = b"\x01\x00" * 8 if r % 2 else b"\x02\x00" * 8
                say("SA %s 8 %s" % (r, base64.b64encode(pcm).decode("ascii")))
            for r, o in items:
                say("SDONE %s %d 0 0.0 1.0 length 0 0 0 0 0 0 0 0.0 0 0 0 0.0" % (r, int(o.get("max_frames") or 1)))
        elif not held:
            respond(rid, obj)
        else:
            # No second request yet: answer the lone one after a short wait.
            def later(rid=rid, obj=obj):
                time.sleep(0.2)
                with lock:
                    if (rid, obj) in held:
                        held.remove((rid, obj))
                        leftover = list(held)
                        held.clear()
                    else:
                        leftover = []
                respond(rid, obj)
                for r, o in leftover:
                    respond(r, o)
            threading.Thread(target=later, daemon=True).start()
    elif line.startswith("SSTOP"):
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
        self.assertIn(chunks, ([b"\x01\x00" * 8], [b"\x02\x00" * 8]))
        self.assertEqual(engine.last.get("finish"), "length")
        raw = seen.read_bytes()
        self.assertIn(b"SPEAK 16 id=1 ", raw)
        self.assertIn(b'"text":"<|speaker:0|> hi"', raw)

    def test_concurrent_speaks_are_routed_by_id(self):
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
        results = {}

        def run(key):
            results[key] = [c for c in engine.speak({"text": f"<|speaker:0|> {key}", "max_frames": 16}, max_frames=16,
                                                      cancel=threading.Event()) if c is not None]
        threads = [threading.Thread(target=run, args=(k,)) for k in ("a", "b")]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=30)
        self.assertEqual(len(results), 2, results)
        self.assertEqual(sorted(results.values()), sorted([[b"\x01\x00" * 8], [b"\x02\x00" * 8]]))


if __name__ == "__main__":
    unittest.main()
