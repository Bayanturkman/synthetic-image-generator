"""STEP 2 - Image processing: find the objects in the image.

Every method starts with the same clean-up (pre-processing).
Every method returns a mask: True = object, False = background.
"""
import cv2
import numpy as np


def clean_up(image):
    """Pre-processing: remove noise with a Gaussian blur."""
    return cv2.GaussianBlur(image, (0, 0), 2.0)


def otsu(image):
    """Method 1: ONE threshold for the whole image. Otsu picks the value."""
    _, mask = cv2.threshold(clean_up(image), 0, 255,
                            cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return mask > 0


def adaptive(image):
    """Method 2: a DIFFERENT threshold for every area of the image."""
    mask = cv2.adaptiveThreshold(clean_up(image), 255,
                                 cv2.ADAPTIVE_THRESH_MEAN_C,
                                 cv2.THRESH_BINARY, 101, -8)
    return mask > 0


def estimate_light(clean, kernel_size=81):
    """Guess the light on the background.

    Opening removes every bright thing smaller than the kernel,
    so the objects go away and only the background light stays.
    """
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                       (kernel_size, kernel_size))
    background = cv2.morphologyEx(clean, cv2.MORPH_OPEN, kernel)
    return cv2.GaussianBlur(background, (0, 0), 20)


def light_corrected(image, kernel_size=81):
    """Method 3 (ours): fix the light first, then Otsu, then clean the mask."""
    clean = clean_up(image)
    light = estimate_light(clean, kernel_size)
    flat = cv2.subtract(clean, light)          # objects stay, light goes away
    _, mask = cv2.threshold(flat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, small)    # remove dots
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, small)   # fill tiny holes
    return mask > 0


METHODS = {"Otsu": otsu, "Adaptive": adaptive, "Light-corrected": light_corrected}


def count_objects(mask, min_area=150):
    """Count separate objects. Very small spots are ignored."""
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    return int((stats[1:, cv2.CC_STAT_AREA] >= min_area).sum())
