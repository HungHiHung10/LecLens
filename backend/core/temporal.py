from typing import Tuple


def compute_temporal_iou(pred_interval: Tuple[float, float], gt_interval: Tuple[float, float]) -> float:
    """
    Computes 1D temporal Intersection over Union (IoU) between prediction and ground truth.
    """
    p_s, p_e = pred_interval
    g_s, g_e = gt_interval

    inter_start = max(p_s, g_s)
    inter_end = min(p_e, g_e)
    inter = max(0.0, inter_end - inter_start)

    union = (p_e - p_s) + (g_e - g_s) - inter
    if union <= 0.0:
        return 0.0
    return float(inter / union)
