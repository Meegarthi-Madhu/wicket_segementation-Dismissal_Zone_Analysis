# Cricket Analytics Studio | Windows local prototype

## One-time transfer from Colab
Run `export_from_colab.py` in Colab with `runpy.run_path('export_from_colab.py', run_name='__main__')`. It reads the trusted Cricket_OCR_Benchmark Drive checkpoints; checks model and code hashes; recomputes actual score, ADBR and trajectory results; renders the ten deliveries, progressive videos and expanded heatmaps; and writes `Cricket_Studio_PC_Assets.zip` in Drive. It does not retrain or run new model inference. Extract that archive **inside this project folder**, so `data/results/match03/summary.json` and `data/models/ball/best.pt` exist. The original source video is included for local replay. The latest combined spatial CSV is padded with explicit unresolved rows, preserving each provisional estimate's provenance.

## Windows setup
1. Install Python (3.11–3.13 recommended) and Node.js LTS if absent. Open this project folder in VS Code.
2. Run `setup.bat` once. Internet is required for initial Python and npm package installation. This sets up a local venv, installs the analysis/viewer dependencies, and builds React.
3. Run `start.bat`, then open `http://127.0.0.1:8000`. Saved match playback and cached algorithm recomputation do not need YOLO or OCR packages, a GPU, or Colab. Use the dashboard dataset selector, then Deliveries and Heatmaps. The data must have been extracted first.
4. Run `install_yolo.bat` for actual short-clip detection on CPU. Restart the backend. Choose a continuous 1280×720 constant-FPS delivery clip, at most 8 seconds/480 frames; select Quick delivery. No wicket recognition is performed in this mode.
5. Optional: run `install_ocr.bat` after YOLO setup to try the full-match mode. It requires the transferred local OCR model directories. This path is experimental, untested on Windows, and CPU processing can take hours. A repeated full-mode upload of the same input with the same environment resumes saved controller stages. If the identity changes, use a separate run or deliberately archive the previous run directory rather than silently reusing it.

The app is served on localhost only. No cloud inference is used. Fresh processing requires local model weights and a compatible runtime. For inference, the input must be constant-frame-rate; metadata and dimensions are checked, but variable frame rates have not been independently validated. The existing algorithm handles supported native FPS values. No automatic metric calibration is offered for new videos.

## Data and source integrity
- The `pipeline/` Python modules are the recovered research implementations, including the original trajectory visualization and extended count-based heatmaps. `backend/` provides the application wrapper. `frontend/` contains React source. No original research files are modified.
- Existing match results: ten wicket deliveries, 159 retained flight observations, ten top bounce candidates, three historical provisional metric locations if the latest CSV matches the currently reported results. Actual export computes counts from files, rather than inventing them.
- All metric positions are manual-assisted and physically unverified. The image-plane heatmaps are counts in pixel bins, not physical pitch density or dismissal probability. Mixed camera views are not registered.
- Development benchmark performance is not held-out test accuracy. The app shows actual saved development metrics. Paper comparison and final presentation should use the verified paper separately; no unverified paper metric is embedded.
- The data pickle is a trusted export of your own development checkpoints. Do not replace it with an untrusted file. Video uploads are not treated as pickles or Python code.
- All downloaded videos and CSVs are locally served; generated outputs remain under `data/results` and the full controller's persistent stage caches under `data/runs`. To avoid accidental replacement, replay creates a new result ID.

## Troubleshooting
- `python` or `npm` not found: install the corresponding tool and restart your terminal. If Python dependencies fail, use a supported Python version and send the actual error.
- Missing results: ensure `data` is directly inside this project, not in a nested duplicate folder.
- Fresh inference fails: check `install_yolo.bat` and the correct `.pt` paths; model weights are checked against the exported hashes. Do not upgrade or retrain indiscriminately.
- Full OCR fails: keep using Quick delivery and the cached benchmark, and report the exact exception. The full-mode local OCR constructor and package compatibility still need real smoke testing.
- Local playback: original and annotated delivery files are silent H.264 MP4s. Browser seeking uses HTTP byte ranges.
- If port 8000 is busy, stop the existing server or choose another port and open that URL.

## Validation performed in the build environment
Python compilation/imports, FastAPI health/list endpoints, rejection of invalid upload extension, synthetic video generation with exact expected frame counts for original and annotated H.264 clips, synthetic heatmaps, JSON publishing, and HTTP byte-range streaming passed. React JSX transpilation passed. The npm dependency installation/production build and Windows execution have not been performed in this environment. No actual cricket checkpoint or trained weight was executed locally here; the Colab transfer and local smoke test are mandatory. The optional full-match path is not independently validated.
