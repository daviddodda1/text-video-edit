# TV-Edit

Transcript-driven audio/video cutter with a local browser UI and a local WhisperX backend.

## What it does

- Import an audio or video file
- Transcribe it locally with WhisperX
- Click words to cut or keep them
- Preview the edited result from a prerendered cut preview
- Export the final edited media

## Requirements

- macOS or Linux
- Python 3.11 recommended
- `ffmpeg` installed and available on `PATH`

## First-time setup

Create a virtual environment and install the Python backend dependencies:

```bash
python3.11 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install numpy whisperx
```

Notes:

- The first transcription will download WhisperX model assets if they are not already cached.
- That first run can take a while.

## Run the app

Start the local server:

```bash
./serve.sh
```

Then open:

```text
http://127.0.0.1:8000
```

## What `serve.sh` does

`serve.sh`:

- uses `.venv/bin/python`
- checks that required Python packages are installed in the venv
- installs missing `numpy` / `whisperx` into the venv if needed
- starts `server.py`

If `.venv` does not exist yet, the script will stop and tell you to create it first.

## Typical workflow

1. Run `./serve.sh`
2. Open `http://127.0.0.1:8000`
3. Drop in an audio or video file
4. Wait for transcription/import to finish
5. Use `Cut` mode to mark transcript words
6. Wait for the cut preview to rerender automatically
7. Play the preview
8. Export

## Troubleshooting

### `ffmpeg` not found

Install ffmpeg and make sure it is on your `PATH`.

### Transcription looks stuck

The UI now shows a live transcription pulse, but long files can still take time on CPU.
The first run is usually the slowest because models may be downloaded and cached.

### `serve.sh` fails during package install

That usually means:

- no internet connection
- `pip` cannot reach package indexes
- the Python version in the venv is incompatible

In that case, recreate the venv with Python 3.11 and retry.

### Preview is disabled

The app uses a prerendered cut preview. Playback is temporarily blocked while that preview is being regenerated after edits.
