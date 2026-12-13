# Cricket Analytics Studio

An AI-powered cricket video analysis platform for automated wicket-event
identification, delivery segmentation, ball trajectory analysis, virtual
pitch mapping and bowling insights.

The application combines computer vision, deep learning, optical character
recognition and spatial analysis with an interactive web interface.

## Features

- OCR-guided wicket-event identification
- Automated delivery segmentation
- YOLO-based ball, pitch and scoreboard detection
- Automatic video preprocessing
- Ball trajectory tracking and visualization
- Ranked bounce-point estimation
- Automatic pitch calibration and virtual pitch mapping
- Bowling insights and spatial heatmaps
- Interactive delivery timeline
- Original and annotated video playback
- Frame-by-frame navigation and playback speed controls
- Five selectable interface themes
- CSV and annotated video downloads
- NVIDIA CUDA acceleration with CPU support
- Local processing without cloud inference

## Technology Stack

| Layer | Technology |
|---|---|
| Frontend | React, Vite, JavaScript, CSS |
| Backend | FastAPI, Uvicorn |
| Object Detection | YOLOv8, Ultralytics |
| Deep Learning | PyTorch, Torchvision |
| OCR | PaddleOCR |
| Video Processing | OpenCV, FFmpeg |
| Data Processing | NumPy, Pandas |
| Visualization | Matplotlib |
| GPU Acceleration | NVIDIA CUDA |
| Version Control | Git and GitHub |

## System Architecture

```mermaid
flowchart TD
    A[Cricket Video Input] --> B[Video Preprocessing]
    B --> C[FastAPI Backend]
    C --> D[Scoreboard Detection and OCR]
    C --> E[Ball and Pitch Detection]
    D --> F[Wicket Event Identification]
    F --> G[Delivery Segmentation]
    E --> H[Ball Tracking]
    G --> H
    H --> I[Trajectory and Bounce Analysis]
    I --> J[Virtual Pitch Mapping]
    J --> K[Bowling Insights and Heatmaps]
    K --> L[React Interactive Dashboard]
    L --> M[Video and CSV Export]
```

The diagram represents the overall research pipeline.
Individual processing modes use different subsets of these stages.

## System Requirements

### Recommended configuration

- Windows 10 or Windows 11
- Python 3.13
- Node.js 24 LTS
- 16 GB RAM recommended
- Sufficient storage for videos, models and analysis results
- Compatible NVIDIA GPU for accelerated inference

### Verified development environment

| Component | Version |
|---|---|
| Python | 3.13.9 |
| Node.js | 24.18.0 |
| npm | 11.16.0 |
| PyTorch | 2.15.0+cu132 |
| Torchvision | 0.29.2+cu132 |
| CUDA runtime | 13.2 |
| Ultralytics | 8.4.222 |
| PaddleOCR | 3.7.0 |
| GPU | NVIDIA GeForce RTX 3050 Laptop |
| VRAM | 6 GB |

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/nerellabharath007-oss/Cricket-Analytics-Studio.git
cd Cricket-Analytics-Studio
```

### 2. Install base dependencies

Run:

```bat
setup.bat
```

This creates the Python virtual environment, installs base dependencies,
installs frontend packages and builds the React application.

### 3. Install inference dependencies

For computers with a compatible NVIDIA GPU and driver:

```bat
install_gpu.bat
```

For computers without a compatible NVIDIA GPU:

```bat
install_yolo.bat
```

The CPU installation script preserves an already functioning CUDA environment.

### 4. Install OCR dependencies

For experimental full-match analysis:

```bat
install_ocr.bat
```

### 5. Configure research assets

The trained models, source videos and development results are not
distributed through the Git repository.

Run the provided export_from_colab.py script in the original trusted
Colab research environment:

```python
import runpy
runpy.run_path("export_from_colab.py", run_name="__main__")
```

Extract Cricket_Studio_PC_Assets.zip inside the project directory.

Ensure the required model weights, OCR assets and saved results are
available under the data directory.

### 6. Start the application

```bat
start.bat
```

Open the following address in your browser:

http://127.0.0.1:8000

## Processing Modes

### Quick Delivery Analysis

- Processes a short cricket delivery video.
- Performs fresh ball and pitch inference.
- Produces tracking, trajectory and bounce analysis.
- Does not perform automatic wicket identification.

### Full Match Analysis

- Uses scoreboard OCR and wicket-event detection.
- Identifies and segments relevant deliveries.
- Produces trajectory and spatial analysis.
- Supports persistent research checkpoints.
- Remains experimental and requires compatible OCR assets and runtime.

### Saved Benchmark Analysis

- Uses existing development observations and research results.
- Supports playback and algorithm recomputation.
- Does not represent fresh detector inference.

## Project Structure

```text
Cricket-Analytics-Studio/
|-- backend/
|-- frontend/
|-- pipeline/
|-- data/                     # Local research assets
|-- export_from_colab.py
|-- setup.bat
|-- install_yolo.bat
|-- install_gpu.bat
|-- install_ocr.bat
|-- start.bat
|-- requirements.txt
|-- requirements-lock.txt
|-- requirements-gpu-lock.txt
|-- README.md
|-- STATUS.md
```

## Dependency Management

- requirements.txt: Base application dependencies.
- requirements-lock.txt: Existing CPU environment snapshot.
- requirements-gpu-lock.txt: Verified GPU environment snapshot.

CUDA-enabled PyTorch requires the appropriate PyTorch package index.
The environment snapshots document installed packages but do not,
by themselves, guarantee reproducible installation on every computer.

## GPU Verification

Activate the virtual environment:

```powershell
.\.venv\Scripts\Activate.ps1
```

Check CUDA availability:

```python
import torch

print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    print("CUDA:", torch.version.cuda)
```

The application health endpoint is available at:

http://127.0.0.1:8000/api/health

## Validation

The development system has passed:

- Python dependency compatibility checks
- CUDA arithmetic verification
- Local backend health checks
- Model availability verification
- React production build
- Local frontend and backend integration testing
- Developer-reported GPU benchmarking
- Developer-reported end-to-end application testing
- Developer-reported interface functionality testing

Independent reproduction of these tests and clean-machine installation
validation remain pending.

## Research Limitations

- Camera movement, zoom, blur and occlusion can affect ball detection.
- Ranked bounce candidates are estimates, not confirmed ground contacts.
- Image-plane heatmaps are not physical pitch-density measurements.
- Automatically mapped pitch positions require physical validation.
- Development benchmark results are not independent test accuracy.
- Full-match OCR processing remains experimental.
- The system is intended primarily for post-match analysis.
- Multi-camera 3D reconstruction is outside the current project scope.

## Data Integrity and Privacy

Video processing and inference are performed locally.

Model weights, input videos, research datasets, generated results,
credentials and virtual environments are excluded from Git tracking.

Use only trusted research checkpoints and serialized data files.
Generated results remain under data/results and persistent processing
checkpoints under data/runs.

## Troubleshooting

- Missing models: verify the extracted data directory.
- CUDA unavailable: check NVIDIA drivers and PyTorch compatibility.
- Missing frontend build: run setup.bat.
- OCR initialization failure: use Quick Delivery or Saved Benchmark mode.
- Dependency conflicts: run python -m pip check.
- Port 8000 occupied: stop the existing server before restarting.

## Version History

### v1.1.0 - Creative UI and GPU Edition (Upcoming)

- Creative interface redesign
- Five interface themes
- Interactive delivery timeline
- Dedicated GPU installation support
- Updated environment documentation

### v1.0.0 - Initial Stable Release

- Virtual pitch mapping
- Bowling insights
- Automatic video preprocessing
- CUDA acceleration
- Local cricket video analysis

## Project Status

Active academic research and development.

The project combines artificial intelligence, computer vision and
sports analytics to support automated cricket delivery analysis
and post-match performance review.
