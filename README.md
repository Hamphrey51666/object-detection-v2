# Object Detection for Safety Monitoring

## Overview
This project implements an object detection system using a fine-tuned YOLO model. It processes video input, detects specific weapns, and automatically sends suspicious frames to a receiver computer.

## Features
- Real-time object detection from video
- Fine-tuned YOLO model
- Local Area Network Connection
- Simple and reproducible workflow

## How It Works
1. A video file is selected
2. Each frame is processed using a YOLO model
3. When a target object is detected, the frame is sent to a receiver computer
4. Results are stored in the `detections/` folder

## Installation

Install required packages:
## Usage

Run the inference script or notebook, then:
- Select a video file
- Detection will run automatically
- Results will be saved to a receiver computer

## Tools Used
- Python
- OpenCV
- Ultralytics YOLO
- NumPy



## Note
This project was developed for learning and experimentation in computer vision and machine learning.