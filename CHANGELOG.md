# Changelog

All notable changes to Cricket Analytics Studio are documented here.

## [1.1.0] - 2026-12-13

### Added

- Redesigned interactive React interface.
- Five selectable interface themes.
- Interactive delivery timeline.
- Dedicated NVIDIA CUDA installation script.
- Separate GPU dependency environment snapshot.
- Comprehensive project documentation.
- Project development and validation status tracking.

### Improved

- Dashboard layout and visual hierarchy.
- Delivery exploration experience.
- Interface customization.
- CPU and GPU installation options.
- Protection against accidental replacement of a working CUDA environment.
- Developer onboarding and setup documentation.
- Dependency environment transparency.

### Verified Development Environment

- Python 3.13.9
- Node.js 24.18.0
- npm 11.16.0
- PyTorch 2.15.0+cu132
- Torchvision 0.29.2+cu132
- CUDA 13.2
- NVIDIA GeForce RTX 3050 Laptop GPU with 6 GB VRAM
- Ultralytics 8.4.222
- PaddleOCR 3.7.0

### Validation

- CUDA arithmetic verification passed.
- Python dependency compatibility checks passed.
- Backend health endpoint passed.
- Required detection model files available.
- React production build passed.
- Developer-reported integration testing completed.
- Developer-reported GPU benchmarking completed.
- Developer-reported end-to-end testing completed.
- Developer-reported UI functionality testing completed.

### Known Limitations

- Full-match OCR processing remains experimental.
- Automatic pitch mapping requires independent physical validation.
- Ranked bounce candidates are estimated locations.
- Independent held-out match evaluation remains pending.
- Clean-machine installation reproducibility remains unverified.
- Detailed CPU versus GPU performance measurements are not documented.

## [1.0.0] - Initial Stable Release

### Added

- Local FastAPI backend and React frontend.
- OCR-guided wicket-event identification.
- Automated delivery segmentation.
- YOLO-based ball, pitch and scoreboard detection.
- Ball trajectory tracking and visualization.
- Ranked bounce-point estimation.
- Automatic pitch calibration.
- Virtual pitch mapping.
- Bowling insights.
- Spatial heatmaps.
- Automatic video preprocessing.
- CUDA acceleration.
- Original and annotated delivery playback.
- Frame-by-frame navigation.
- Playback speed controls.
- CSV and video downloads.
- Persistent local analysis results.
- Saved development benchmark recomputation.

### Research Contributions

- ADBR-based delivery boundary refinement.
- Motion-consistent ball tracking.
- Trajectory recovery and flight segmentation.
- Ranked bounce-candidate analysis.
- Pitch-relative spatial analysis.

### Data Integrity

- Research assets and trained weights remain outside Git tracking.
- Development observations retain their experimental provenance.
- Estimated positions are not treated as verified ground truth.
