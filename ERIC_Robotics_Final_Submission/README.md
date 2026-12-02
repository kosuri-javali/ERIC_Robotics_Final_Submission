# Robotics Navigation: Object Detection and Distance Estimation

## 1. Project Overview
This project implements object detection and approximate distance estimation for robotics navigation using YOLOv8n.

The system detects:
- Traffic cones
- Road barriers
- Stop signs

A Gradio image-upload interface provides visual detection results.

## 2. Objectives
- Detect navigation-relevant objects.
- Estimate approximate object distances using camera geometry.
- Optimize inference for edge devices.
- Compare CPU and GPU performance.

## 3. Dataset
Three Roboflow datasets were combined into a unified YOLO-format dataset.
BDD100K was optional in the assignment.

Classes:
- 0: cone
- 1: barrier
- 2: stop_sign

Total images: 7,378
- Training: 5,416
- Validation: 1,005
- Testing: 957

## 4. Model and Training
- Architecture: YOLOv8n
- Pretrained weights: yolov8n.pt
- Input size: 640 x 640
- Transfer learning: Yes

## 5. Distance Estimation
Distance is estimated using the pinhole-camera geometry equation:

D = (W * f) / w

Where D is distance, W is real object width, f is focal length in pixels, and w is detected bounding-box width in pixels.

The estimates are approximate and depend on camera calibration and object dimensions.

## 6. Edge Optimization
The following formats were evaluated:
- YOLOv8n PyTorch
- YOLOv8n ONNX
- YOLOv8n OpenVINO INT8

## 7. Evaluation Results
| Model | Device | Precision | Recall | mAP50 | mAP50-95 | FPS |
|---|---|---:|---:|---:|---:|---:|
| YOLOv8n PyTorch | GPU | 0.9691 | 0.9476 | 0.9653 | 0.8409 | 25.80 |
| YOLOv8n PyTorch | CPU | 0.9691 | 0.9476 | 0.9653 | 0.8409 | 4.02 |
| YOLOv8n ONNX | CPU | 0.9622 | 0.9444 | 0.9626 | 0.8150 | 5.38 |
| YOLOv8n OpenVINO INT8 | CPU | 0.9585 | 0.9431 | 0.9621 | 0.8121 | 10.10 |

## 8. Application
- Image upload
- Object detection
- Bounding-box visualization
- Confidence scores
- Approximate distance estimation
- PyTorch and INT8 model selection

## 9. Project Structure
```text
ERIC-Robotics-Navigation/
├── README.md
├── requirements.txt
├── models/
├── results/
├── src/
├── notebooks/
├── dataset/
└── screenshots/
```

## 10. Limitations
- Distance estimates depend on camera calibration and object dimensions.
- Barrier appearance varies across environments.
- FPS depends on hardware and inference runtime.

## 11. Future Enhancements
- Real-camera calibration.
- Stereo vision and depth estimation.
- Real-time camera inference.
- Further edge optimization.

## 12. Author
Name: Kosuri Javali
Email: kosurijavali05@gmail.com
GitHub: kosuri-javali
