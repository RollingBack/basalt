"""OpenAI-shaped `/v1/audio/speech` for models that expose the engine SPEAK command."""
from __future__ import annotations

import base64
import io
import math
import struct
import wave

from serve.engine.errors import EngineDied, EngineError


def _wav_bytes(pcm_s16le: bytes, rate: int = 44100) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm_s16le)
    return buf.getvalue()


class AudioRoutes:
    def _audio_speech(self, req):
        """POST /v1/audio/speech -> audio/wav or streamed audio/pcm (s16le mono at the model's sample rate)."""
        text = req.get("input")
        if not isinstance(text, str) or not text.strip():
            raise ValueError("input: a non-empty string")
        voice = req.get("voice")
        if voice is not None and not isinstance(voice, str):
            raise ValueError("voice: a string")
        language = req.get("language", "")
        if language is not None and not isinstance(language, str):
            raise ValueError("language: a string")
        instruct = req.get("instructions", req.get("instruct", ""))
        if instruct is not None and not isinstance(instruct, str):
            raise ValueError("instructions: a string")
        self.svc.load()
        info = getattr(self.svc.engine, "info", None) or {}
        speech_kind = info.get("speech_kind")
        qwen3tts = speech_kind == "qwen3tts"
        ming = speech_kind == "ming"
        fireredtts3 = speech_kind == "fireredtts3"
        conditioned = qwen3tts or ming or fireredtts3
        if not conditioned and isinstance(voice, str) and voice and not text.lstrip().startswith("<|speaker:"):
            # Map OpenAI-style voice names onto Drama 3 speaker tags when the text has none.
            tag = voice if voice.startswith("<|speaker:") else "<|speaker:0|>"
            if voice.isdigit():
                if not 0 <= int(voice) <= 15:
                    raise ValueError("voice: speaker id must be 0..15")
                tag = f"<|speaker:{int(voice)}|>"
            text = f"{tag} {text}"
        fmt = (req.get("response_format") or "wav").lower()
        if fmt not in ("wav", "pcm"):
            raise ValueError("response_format: wav or pcm")
        stream = bool(req.get("stream")) or (req.get("stream_format") == "audio")
        max_frames = req.get("max_frames", 600)
        if isinstance(max_frames, bool) or not isinstance(max_frames, int) or not 1 <= max_frames <= 2048:
            raise ValueError("max_frames: an integer in [1, 2048]")
        ref_b64 = req.get("reference_wav_b64")
        ref_transcript = req.get("reference_transcript", "")
        if ref_b64 is not None and not isinstance(ref_b64, str):
            raise ValueError("reference_wav_b64: a string")
        if ref_transcript is not None and not isinstance(ref_transcript, str):
            raise ValueError("reference_transcript: a string")
        ref_transcript = ref_transcript or ""
        if ref_b64 and not ref_transcript.strip() and not conditioned:
            raise ValueError("reference_transcript: required with reference_wav_b64")
        references = req.get("references")
        if references is not None:
            if ref_b64:
                raise ValueError("references and reference_wav_b64 are mutually exclusive")
            if not isinstance(references, list) or len(references) < 2:
                raise ValueError("references: an array of at least two speaker references")
            for item in references:
                if (not isinstance(item, dict) or not isinstance(item.get("reference_wav_b64"), str)
                        or not item["reference_wav_b64"] or not isinstance(item.get("reference_transcript"), str)):
                    raise ValueError("references: each entry needs reference_wav_b64 and reference_transcript")
        sampling = {}
        for name, lo, hi, integral in (("temperature", 0.0, 5.0, False), ("top_p", 1e-6, 1.0, False),
                                       ("top_k", 1, 4096, True), ("seed", 0, 9007199254740991, True)):
            if name not in req or req[name] is None:
                continue
            value = req[name]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"{name}: a finite number")
            if integral and (not isinstance(value, int) or isinstance(value, bool)):
                raise ValueError(f"{name}: an integer")
            if not lo <= value <= hi:
                raise ValueError(f"{name}: must be in [{lo:g}, {hi:g}]")
            sampling[name] = value

        body = {"text": text, "max_frames": max_frames, "stream": stream, **sampling}
        if conditioned:
            if isinstance(voice, str) and voice:
                body["speaker"] = voice
            if isinstance(language, str) and language:
                body["language"] = language
            if isinstance(instruct, str) and instruct:
                body["instruct"] = instruct
        if ref_b64:
            body["reference_wav_b64"] = ref_b64
            body["reference_transcript"] = ref_transcript
        if references is not None:
            body["references"] = references

        cancel = self._client_cancel()
        rate = int(info.get("speech_rate") or 44100)
        if not info.get("speech"):
            self._json(501, {"error": {"type": "unsupported", "code": "unsupported_endpoint",
                                       "message": "/v1/audio/speech needs a speech-capable model"}})
            return
        chunks = []
        try:
            for item in self.svc.engine.speak(body, max_frames=max_frames, cancel=cancel):
                if item is None:
                    continue
                if stream:
                    if not getattr(self, "_audio_hdr", False):
                        self.send_response(200)
                        self.send_header("Content-Type", "audio/pcm")
                        self.send_header("Cache-Control", "no-cache")
                        self.end_headers()
                        self._audio_hdr = True
                    self.wfile.write(item)
                    self.wfile.flush()
                else:
                    chunks.append(item)
        except (EngineDied, EngineError) as e:
            if stream and getattr(self, "_audio_hdr", False):
                self.close_connection = True
                return
            raise

        if stream:
            self.close_connection = True
            return

        pcm = b"".join(chunks)
        if fmt == "pcm":
            data, ctype = pcm, "audio/pcm"
        else:
            data, ctype = _wav_bytes(pcm, rate), "audio/wav"
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)
