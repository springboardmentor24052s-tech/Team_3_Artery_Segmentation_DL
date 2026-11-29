import numpy as np
from scipy.ndimage import distance_transform_edt
from skimage.morphology import skeletonize


def analyze_vessel_mask(mask_pixels: np.ndarray) -> tuple[dict, np.ndarray, np.ndarray]:
    mask = np.asarray(mask_pixels) > 0
    if mask.ndim != 2 or not mask.shape[0] or not mask.shape[1]:
        raise ValueError("Expected a non-empty, two-dimensional vessel mask.")

    centerline = skeletonize(mask)
    distance_map = distance_transform_edt(mask)
    y_coords, x_coords = np.where(centerline)
    widths = distance_map[y_coords, x_coords] * 2
    width_map = np.zeros((*mask.shape, 3), dtype=np.uint8)

    result = {
        "status": "unavailable",
        "mask_pixels": int(mask.sum()),
        "centerline_pixels": int(len(widths)),
        "measurement_available": False,
        "minimum_width_px": None,
        "median_width_px": None,
        "maximum_width_px": None,
        "measurement_unit": "pixels",
        "note": (
            "Experimental geometric measurements from the predicted artery "
            "mask. Pixel widths are not calibrated physical measurements or "
            "stenosis diagnoses."
        ),
    }

    if len(widths):
        minimum = float(widths.min())
        maximum = float(widths.max())
        width_range = maximum - minimum
        normalized = (
            (widths - minimum) / width_range
            if width_range > 0
            else np.full(widths.shape, 0.5)
        )
        colors = np.column_stack(
            (
                np.round(255 * (1 - normalized)),
                np.round(255 * normalized),
                np.full(len(widths), 40),
            )
        ).astype(np.uint8)
        width_map[y_coords, x_coords] = colors
        result.update(
            status="completed",
            measurement_available=True,
            minimum_width_px=round(minimum, 2),
            median_width_px=round(float(np.median(widths)), 2),
            maximum_width_px=round(maximum, 2),
        )

    return result, centerline, width_map
