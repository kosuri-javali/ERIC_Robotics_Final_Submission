"""
Gradio application for robotics object detection and approximate distance estimation.
"""

import os
import sys
import gradio as gr

from detection import RoboticsDetector
from distance_estimation import estimate_distance

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "best.pt")

detector = RoboticsDetector(MODEL_PATH)


def run_detection(image, confidence, focal_length, cone_width, barrier_width, sign_width):
    if image is None:
        return None, "Please upload an image.", []

    result = detector.model.predict(
        source=image,
        conf=confidence,
        imgsz=640,
        verbose=False
    )[0]

    annotated = result.plot()
    detections = []

    widths = {
        "cone": cone_width,
        "barrier": barrier_width,
        "stop_sign": sign_width
    }

    names = result.names

    if result.boxes is not None:
        for box in result.boxes:
            class_id = int(box.cls[0])
            class_name = names[class_id]
            confidence_score = float(box.conf[0])

            x1, y1, x2, y2 = box.xyxy[0].tolist()
            box_width = x2 - x1

            real_width = widths.get(class_name)
            distance = estimate_distance(
                box_width, real_width, focal_length
            ) if real_width and focal_length else None

            detections.append([
                class_name,
                round(confidence_score, 3),
                f"{distance} m" if distance is not None else "Calibration required"
            ])

    return annotated[:, :, ::-1], f"Detected {len(detections)} object(s). Distance values are approximate.", detections


demo = gr.Interface(
    fn=run_detection,
    inputs=[
        gr.Image(type="numpy", label="Upload road image"),
        gr.Slider(0.1, 0.9, value=0.25, step=0.05, label="Confidence threshold"),
        gr.Number(value=1135, label="Focal length (pixels)"),
        gr.Number(value=0.10, label="Assumed cone width (m)"),
        gr.Number(value=0.50, label="Assumed barrier width (m)"),
        gr.Number(value=0.60, label="Assumed stop sign width (m)")
    ],
    outputs=[
        gr.Image(label="Annotated detection"),
        gr.Textbox(label="Summary"),
        gr.Dataframe(
            headers=["Object", "Confidence", "Approximate distance"],
            label="Detection results"
        )
    ],
    title="Robotics Navigation: Object Detection and Distance Estimation",
    description="YOLOv8n detects cones, barriers and stop signs. Distance estimates are illustrative and require camera calibration and actual object dimensions for reliable use."
)

if __name__ == "__main__":
    demo.launch()
