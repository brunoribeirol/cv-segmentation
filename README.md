# Computer Vision Segmentation

Real-time instance segmentation using webcam, Ultralytics YOLO, and OpenCV.

## Features

- Real-time webcam segmentation
- Instance masks drawn on screen
- Simple and clean starter project
- Easy to extend later

## Requirements

- Python 3.10+
- Webcam enabled

## Installation

```bash
python -m venv .venv

Windows
.venv\Scripts\activate

Linux/macOS
source .venv/bin/activate
```

## Install dependencies:

```bash
pip install -r requirements.txt
```

## Run

Default camera:

```bash
python app.py
```

## Another camera index:

```bash
python app.py 1
```

## Controls

Press q to quit

## Notes

The first run may download the segmentation model automatically.

---

## Como rodar

No terminal, dentro da pasta do projeto:

```bash

python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python app.py

No Windows, a ativação muda para:

.venv\Scripts\activate
```
