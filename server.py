#!/usr/bin/env python3
import cgi
import json
import os
import shutil
import sys
import tempfile
from http.server import HTTPServer, SimpleHTTPRequestHandler

import numpy as np
import whisperx

APP_ROOT = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
HOST = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("HOST", "127.0.0.1")
PORT = int(sys.argv[2] if len(sys.argv) > 2 else os.environ.get("PORT", "8000"))
WHISPERX_MODEL = os.environ.get("WHISPERX_MODEL", "small")
WHISPERX_DEVICE = os.environ.get("WHISPERX_DEVICE", "cpu")
WHISPERX_COMPUTE_TYPE = os.environ.get("WHISPERX_COMPUTE_TYPE", "int8")
WHISPERX_BATCH_SIZE = int(os.environ.get("WHISPERX_BATCH_SIZE", "4"))
MODEL_DIR = os.environ.get("WHISPERX_MODEL_DIR")

_TRANSCRIBE_MODEL = None
_ALIGN_MODELS = {}


def json_response(handler, status, payload):
    data = json.dumps(normalize_json(payload)).encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json")
    handler.send_header("Access-Control-Allow-Origin", "*")
    handler.send_header("Content-Length", str(len(data)))
    handler.end_headers()
    handler.wfile.write(data)


def merge_cut_ranges(ranges):
    merged = []
    for current in sorted(ranges, key=lambda item: item["start"]):
        if merged and current["start"] <= merged[-1]["end"]:
            merged[-1]["end"] = max(merged[-1]["end"], current["end"])
        else:
            merged.append({"start": current["start"], "end": current["end"]})
    return merged


def invert_cut_ranges(cut_ranges, duration):
    segments = []
    cursor = 0.0
    for cut in cut_ranges:
        if cut["start"] > cursor:
            segments.append({"start": cursor, "end": cut["start"]})
        cursor = cut["end"]
    if cursor < duration:
        segments.append({"start": cursor, "end": duration})
    return segments


def compute_padding_plan(words, duration, padding):
    cut_ranges = []
    for word in words:
        if word.get("active", True):
            continue
        start = max(0.0, float(word.get("start", 0.0)) - padding)
        end = min(duration, float(word.get("end", 0.0)) + padding)
        cut_ranges.append({"start": start, "end": end})

    merged = merge_cut_ranges(cut_ranges)
    return {
        "strategy": "padding",
        "cutRanges": merged,
        "segments": invert_cut_ranges(merged, duration),
    }


def midpoint(a, b):
    return (a + b) / 2.0


def compute_midpoint_plan(words, duration, padding):
    cut_ranges = []
    idx = 0
    while idx < len(words):
        if words[idx].get("active", True):
            idx += 1
            continue

        start_idx = idx
        while idx + 1 < len(words) and not words[idx + 1].get("active", True):
            idx += 1
        end_idx = idx

        first_cut = words[start_idx]
        last_cut = words[end_idx]
        prev_word = words[start_idx - 1] if start_idx > 0 else None
        next_word = words[end_idx + 1] if end_idx + 1 < len(words) else None

        if prev_word is not None:
            start = midpoint(float(prev_word.get("end", 0.0)), float(first_cut.get("start", 0.0)))
        else:
            start = max(0.0, float(first_cut.get("start", 0.0)) - padding)

        if next_word is not None:
            end = midpoint(float(last_cut.get("end", 0.0)), float(next_word.get("start", duration)))
        else:
            end = min(duration, float(last_cut.get("end", duration)) + padding)

        cut_ranges.append({
            "start": max(0.0, start),
            "end": min(duration, end),
        })
        idx += 1

    merged = merge_cut_ranges(cut_ranges)
    return {
        "strategy": "midpoint",
        "cutRanges": merged,
        "segments": invert_cut_ranges(merged, duration),
    }


def compute_cut_plan(payload):
    words = payload.get("words") or []
    duration = float(payload.get("duration") or 0.0)
    padding = max(0.0, float(payload.get("padding") or 0.0))
    strategy = payload.get("strategy") or "midpoint"

    if duration <= 0:
        raise ValueError("duration must be > 0")

    if strategy == "padding":
        return compute_padding_plan(words, duration, padding)
    if strategy == "midpoint":
        return compute_midpoint_plan(words, duration, padding)
    raise ValueError(f"unsupported strategy: {strategy}")


def normalize_json(value):
    if isinstance(value, dict):
        return {key: normalize_json(item) for key, item in value.items()}
    if isinstance(value, list):
        return [normalize_json(item) for item in value]
    if isinstance(value, tuple):
        return [normalize_json(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def get_transcribe_model():
    global _TRANSCRIBE_MODEL
    if _TRANSCRIBE_MODEL is None:
        _TRANSCRIBE_MODEL = whisperx.load_model(
            WHISPERX_MODEL,
            WHISPERX_DEVICE,
            compute_type=WHISPERX_COMPUTE_TYPE,
            vad_method="silero",
            language=None,
            download_root=MODEL_DIR,
        )
    return _TRANSCRIBE_MODEL


def get_align_model(language_code):
    if language_code not in _ALIGN_MODELS:
        align_model, metadata = whisperx.load_align_model(
            language_code=language_code,
            device=WHISPERX_DEVICE,
            model_dir=MODEL_DIR,
        )
        _ALIGN_MODELS[language_code] = (align_model, metadata)
    return _ALIGN_MODELS[language_code]


def save_uploaded_file(form_file):
    suffix = os.path.splitext(form_file.filename or "")[1] or ".wav"
    tmp = tempfile.NamedTemporaryFile(prefix="tv-edit-upload-", suffix=suffix, delete=False)
    try:
        shutil.copyfileobj(form_file.file, tmp)
        return tmp.name
    finally:
        tmp.close()


def transcribe_file_local(file_path):
    audio = whisperx.load_audio(file_path)
    duration = round(len(audio) / 16000.0, 3)

    model = get_transcribe_model()
    result = model.transcribe(audio, batch_size=WHISPERX_BATCH_SIZE)
    language = result.get("language") or "en"
    align_model, align_metadata = get_align_model(language)
    aligned = whisperx.align(
        result["segments"],
        align_model,
        align_metadata,
        audio,
        WHISPERX_DEVICE,
    )

    words = []
    for idx, word in enumerate(aligned.get("word_segments", [])):
        start = word.get("start")
        end = word.get("end")
        text = word.get("word", "")
        if not text or start is None or end is None:
            continue
        start = float(start)
        end = float(end)
        if start <= 0 or end <= start:
            continue
        words.append({
            "index": len(words),
            "word": text,
            "start": start,
            "end": end,
            "score": word.get("score"),
        })

    return {
        "language": language,
        "duration": duration,
        "segments": aligned.get("segments", []),
        "words": words,
    }


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, directory=None, **kwargs):
        super().__init__(*args, directory=directory or APP_ROOT, **kwargs)

    def end_headers(self):
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        super().end_headers()

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "POST, GET, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type")
        self.send_header("Access-Control-Max-Age", "86400")
        self.end_headers()

    def do_POST(self):
        if self.path.startswith("/api/transcriptions"):
            self.handle_local_transcription()
            return
        if self.path.startswith("/api/cut-plan"):
            self.handle_cut_plan()
            return
        self.send_error(404)

    def handle_local_transcription(self):
        form = cgi.FieldStorage(
            fp=self.rfile,
            headers=self.headers,
            environ={
                "REQUEST_METHOD": "POST",
                "CONTENT_TYPE": self.headers.get("Content-Type", ""),
            },
        )
        file_field = form["file"] if "file" in form else None
        if file_field is None or not getattr(file_field, "file", None):
            json_response(self, 400, {"error": "missing file"})
            return

        tmp_path = None
        try:
            tmp_path = save_uploaded_file(file_field)
            payload = transcribe_file_local(tmp_path)
            json_response(self, 200, payload)
        except Exception as err:
            json_response(self, 500, {"error": str(err)})
        finally:
            if tmp_path and os.path.exists(tmp_path):
                os.unlink(tmp_path)

    def handle_cut_plan(self):
        length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(length)
        try:
            payload = json.loads(body.decode("utf-8"))
            plan = compute_cut_plan(payload)
        except (json.JSONDecodeError, ValueError, TypeError) as err:
            json_response(self, 400, {"error": str(err)})
            return

        json_response(self, 200, plan)


def create_server(host=HOST, port=PORT):
    return HTTPServer((host, port), Handler)


def run_server(host=HOST, port=PORT):
    print("──────────────────────────────────────────")
    print(f"  TV-Edit  →  http://{host}:{port}")
    print("  API routes: /api/transcriptions, /api/cut-plan")
    print(f"  WhisperX: model={WHISPERX_MODEL} device={WHISPERX_DEVICE} compute={WHISPERX_COMPUTE_TYPE}")
    print("──────────────────────────────────────────")
    print(f"Listening on {host}:{port} …")
    create_server(host, port).serve_forever()


if __name__ == "__main__":
    run_server()
