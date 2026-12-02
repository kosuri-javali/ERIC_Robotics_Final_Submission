"""
Inference benchmarking utilities for robotics object detection.
"""

import time
import torch
from ultralytics import YOLO


def benchmark_model(model_path, image_paths, device="cpu", confidence=0.25):
    model = YOLO(model_path)

    # Warm-up
    if image_paths:
        model.predict(
            source=image_paths[0],
            device=device,
            conf=confidence,
            verbose=False
        )

    start_time = time.time()

    for image_path in image_paths:
        model.predict(
            source=image_path,
            device=device,
            conf=confidence,
            verbose=False
        )

    elapsed_time = time.time() - start_time
    fps = len(image_paths) / elapsed_time if elapsed_time > 0 else 0

    return {
        "device": device,
        "images": len(image_paths),
        "time_seconds": round(elapsed_time, 2),
        "fps": round(fps, 2)
    }
