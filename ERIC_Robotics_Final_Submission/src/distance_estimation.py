"""
Approximate distance estimation using pinhole camera geometry.
"""

def estimate_distance(box_width_pixels, real_object_width_m, focal_length_pixels):
    """
    Estimate distance using D = (W * f) / w.

    Args:
        box_width_pixels: Detected bounding-box width in pixels.
        real_object_width_m: Assumed real-world object width in metres.
        focal_length_pixels: Camera focal length in pixels.

    Returns:
        Estimated distance in metres, or None for invalid inputs.
    """
    if box_width_pixels <= 0 or real_object_width_m <= 0 or focal_length_pixels <= 0:
        return None

    distance = (real_object_width_m * focal_length_pixels) / box_width_pixels
    return round(distance, 2)
