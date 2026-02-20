# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

QR code detection and interpretation system for Jetson NX with Intel RealSense D435I camera. Provides 3D positioning of detected QR codes and AI-powered content interpretation with security analysis.

## Commands

```bash
# Run QR scanner
./scan_qr                      # Continuous scan (needs display)
./scan_qr --no-display         # Headless mode (SSH/terminal)
./scan_qr single               # Single scan mode
./scan_qr test                 # Test AI interpreter without camera

# Direct Python usage
python3 qr_detector.py --single --no-depth    # Single scan without depth
python3 qr_vision_ai.py                       # Test AI interpretation

# Install dependencies
pip3 install -r requirements.txt
```

## Architecture

```
qr_detector.py          # Main entry point
├── RealSenseCamera     # Camera wrapper with depth alignment
├── QRDetector          # QR detection (pyzbar primary, OpenCV fallback)
├── VisionInterpreter   # Basic content classification
└── QRScanner           # Combines all components, handles scanning loop

qr_vision_ai.py         # Advanced AI interpretation (standalone module)
├── QRContentClassifier # Regex-based content type detection (12 types)
├── QRSecurityAnalyzer  # Phishing/malware URL detection
├── JetsonVisionModel   # ONNX/TensorRT model loader (optional)
└── AIVisionInterpreter # Combines classification + security analysis
```

## Key Classes

- **QRCode** (dataclass): Detected QR with `data`, `rect`, `polygon`, `center_3d` (x,y,z in meters)
- **InterpretationResult** (dataclass): Full analysis with `content_type`, `parsed_data`, `warnings`, `risk_score`

## Supported QR Content Types

URL, WiFi, Email, Phone, Location (geo), Contact (vCard), Calendar, Product (UPC/EAN), Crypto (Bitcoin/Ethereum), JSON, Numeric, Text

## Hardware Requirements

- Intel RealSense D435I camera (depth + RGB)
- Jetson NX (CUDA optional, TensorRT optional for ONNX acceleration)

## Headless Operation

Use `--no-display` flag when running via SSH or without X11. The `scan_qr` script automatically uses `xvfb-run` for headless mode:
```bash
./scan_qr --no-display         # Headless continuous scan (recommended)
./scan_qr single --no-display  # Headless single scan
```

For direct Python usage, wrap with `xvfb-run`:
```bash
xvfb-run python3 qr_detector.py --no-display
```

This is required because OpenCV's bundled Qt conflicts with system Qt on headless systems.
