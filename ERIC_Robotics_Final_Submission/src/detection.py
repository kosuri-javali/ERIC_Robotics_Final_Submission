"""
YOLOv8 object detection module for robotics navigation.
"""

from ultralytics import YOLO


class RoboticsDetector:
    def __init__(self, model_path, confidence=0.25):
        self.model = YOLO(model_path)
        self.confidence = confidence

    def detect(self, image):
        results = self.model.predict(
            source=image,
            conf=self.confidence,
            imgsz=640,
            verbose=False
        )
        return results[0]
