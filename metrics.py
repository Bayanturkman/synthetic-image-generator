"""STEP 3 - Compare our mask with the ground truth."""


def iou(mask, truth):
    """Overlap area / total area of both. 1 = perfect, 0 = no overlap."""
    union = (mask | truth).sum()
    return float((mask & truth).sum() / union) if union else 1.0


def dice(mask, truth):
    """2 x overlap / (area of mask + area of truth)."""
    total = mask.sum() + truth.sum()
    return float(2 * (mask & truth).sum() / total) if total else 1.0


def accuracy(mask, truth):
    """Correct pixels / all pixels. Can look good even when the mask is bad."""
    return float((mask == truth).mean())


METRICS = {"IoU": iou, "Dice": dice, "Accuracy": accuracy}
