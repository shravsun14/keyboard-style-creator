# Keyboard Style Creator

A local audio workflow for building Yamaha PSR-SX style resources from a full mix or separate stems. The studio can separate a mix into stems, detect and cluster drum hits, process bass and melodic material, arrange style sections, audition results, and export a Format 1 MIDI file, one-shot kit archive, and Yamaha Expansion Manager mapping guide.

## Project structure

- `server.py` provides the browser studio API and stores each session's uploads and generated files under `output_studio/`.
- `app.py` provides an alternate Gradio interface for the simpler drum kit and MIDI pipeline.
- `stem2yamahasx/` contains audio analysis, stem separation, MIDI generation, preview rendering, and export logic.
- `static/` contains the browser interface.
- `tools/render_dls_midi.swift` and `bin/render_dls_midi` support the optional macOS DLS soundfont renderer.
- `tests/` contains the project's automated tests.

## Requirements

Python 3.10 or newer and the packages listed in `requirements.txt`. Audio source separation uses Demucs and PyTorch and may require significant disk space and processing time. The bundled DLS renderer is a macOS x86-64 executable; the core conversion workflows do not require it.

Create an environment and install dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Run the studio

From this folder:

```bash
uvicorn server:app --host 127.0.0.1 --port 8000
```

Open <http://127.0.0.1:8000>. The Gradio interface can be launched separately with `python app.py`.

## Outputs and privacy

Uploads, intermediate audio, and exported resources are written to `output_studio/` or `output/`. These folders are generated at runtime and are ignored by Git. Keep permission to use any audio you upload or distribute. Avoid uploading copyrighted or private source audio to a public repository.

## Credits

Designed by Shravan Sundar, who created the system architecture. AI assisted with coding.
