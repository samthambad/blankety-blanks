from typing import List, Dict, Any, Optional
from flask import Flask, request, jsonify
import numpy as np

app = Flask(__name__)

def _validate_series_payload(payload: Any) -> List[List[Optional[float]]]:
    """
    Validate and normalize incoming JSON payload to a List[List[Optional[float]]].
    Expects: { "series": [[...1000...], ...100...] }
    """
    if not isinstance(payload, dict):
        raise ValueError("Body must be a JSON object.")
    if "series" not in payload:
        raise ValueError("Missing required key 'series'.")
    series = payload["series"]
    if not isinstance(series, list) or len(series) != 100:
        raise ValueError("'series' must be a list of exactly 100 lists")
    out: List[List[Optional[float]]] = []
    for i, row in enumerate(series):
        if not isinstance(row, list) or len(row) != 1000:
            raise ValueError(f"Each series must have exactly 1000 elements (bad series index {i})")
        norm_row: List[Optional[float]] = []
        for j, v in enumerate(row):
            if v is None:
                norm_row.append(None)
            elif isinstance(v, (int, float)) and not isinstance(v, bool):
                norm_row.append(float(v))
            else:
                raise ValueError(f"Value at series[{i}][{j}] must be a number or null")
        out.append(norm_row)
    return out

# ----------------------------
# Core Imputation Logic
# ----------------------------

def _linear_interp_with_edge_extrapolation(x: np.ndarray) -> np.ndarray:
    """
    Fill NaNs via linear interpolation for interior gaps and linear edge extrapolation.
    If the entire array is NaN, return zeros.
    """
    y = x.astype(float).copy()
    n = y.size

    # If all NaN, return zeros (stable fallback)
    if np.all(np.isnan(y)):
        return np.zeros_like(y)

    idx = np.arange(n)
    mask = ~np.isnan(y)
    known_idx = idx[mask]
    known_vals = y[mask]

    # If only one known point, fill with that constant
    if known_vals.size == 1:
        y[:] = float(known_vals[0])
        return y

    # Interior interpolation
    y_interp = np.interp(idx, known_idx, known_vals)

    # Edge extrapolation: linear using first/last two known points
    # Left edge
    first_two_idx = known_idx[:2]
    first_two_vals = known_vals[:2]
    left_slope = (first_two_vals[1] - first_two_vals[0]) / (first_two_idx[1] - first_two_idx[0])
    left_intercept = first_two_vals[0] - left_slope * first_two_idx[0]

    # Right edge
    last_two_idx = known_idx[-2:]
    last_two_vals = known_vals[-2:]
    right_slope = (last_two_vals[1] - last_two_vals[0]) / (last_two_idx[1] - last_two_idx[0])
    right_intercept = last_two_vals[1] - right_slope * last_two_idx[1]

    # Construct result combining interior interp + edge extrapolation
    y_filled = y_interp
    # Replace left of first known index
    left_cut = known_idx[0]
    if left_cut > 0:
        left_range = np.arange(0, left_cut)
        y_filled[left_range] = left_slope * left_range + left_intercept
    # Replace right of last known index
    right_cut = known_idx[-1]
    if right_cut < n - 1:
        right_range = np.arange(right_cut + 1, n)
        y_filled[right_range] = right_slope * right_range + right_intercept

    return y_filled


def _local_poly_refine(y_filled: np.ndarray, orig_nan_mask: np.ndarray, half_window: int = 3) -> np.ndarray:
    """
    For each originally missing index, locally fit a polynomial (deg 2 if possible else deg 1)
    using neighbors within +/- half_window, then blend prediction with the initial linear/extrapolated value.
    This reduces interpolation artifacts and respects local curvature without over-smoothing.
    """
    y = y_filled.copy()
    n = y.size

    if half_window < 1:
        return y

    for k in np.where(orig_nan_mask)[0]:
        lo = max(0, k - half_window)
        hi = min(n - 1, k + half_window)
        xs = np.arange(lo, hi + 1)
        ys = y[lo : hi + 1]

        # Require at least 3 points for quadratic, else linear if >=2, else skip
        deg = 2 if xs.size >= 3 else (1 if xs.size >= 2 else None)
        if deg is None:
            continue
        try:
            coeffs = np.polyfit(xs, ys, deg=deg)
            poly_pred = float(np.polyval(coeffs, k))
            lin_pred = float(y[k])
            # Blend to avoid instability; heavier weight on local poly
            y[k] = 0.7 * poly_pred + 0.3 * lin_pred
        except Exception:
            # In case of any numerical issue, keep existing value
            continue

    return y


def _stability_guard(y: np.ndarray, hard_clip: float = 1e6) -> np.ndarray:
    """
    Ensure no NaN/Inf and clamp extreme excursions (as a final safety net).
    """
    out = y.copy()
    # Replace non-finite values with nearest finite neighbor or zero
    nonfinite = ~np.isfinite(out)
    if np.any(nonfinite):
        # Fill with zero first
        out[nonfinite] = 0.0
    # Hard clip to avoid exploding predictions
    np.clip(out, -hard_clip, hard_clip, out=out)
    return out


def impute_series_row(row: List[Optional[float]]) -> List[float]:
    arr = np.array([np.nan if (v is None) else float(v) for v in row], dtype=float)
    orig_nan_mask = np.isnan(arr)

    # 1) Linear + edge extrapolation
    filled = _linear_interp_with_edge_extrapolation(arr)

    # 2) Local polynomial refinement on originally-missing points
    refined = _local_poly_refine(filled, orig_nan_mask, half_window=3)

    # 3) Stability guard
    safe = _stability_guard(refined, hard_clip=1e6)

    # Guarantee all finite
    if not np.all(np.isfinite(safe)):
        # As a last resort, fall back to the simple filled array
        safe = _stability_guard(filled, hard_clip=1e6)

    return safe.astype(float).tolist()


def impute_all(series: List[List[Optional[float]]]) -> List[List[float]]:
    return [impute_series_row(row) for row in series]


# ----------------------------
# API Endpoint (Flask)
# ----------------------------
@app.route("/blankety", methods=["POST"])
def blankety() -> Any:
    try:
        payload = request.get_json(force=True, silent=False)
        series = _validate_series_payload(payload)
        answer = impute_all(series)
        return jsonify({"answer": answer}), 200
    except ValueError as e:
        return jsonify({"detail": str(e)}), 400
    except Exception as e:
        return jsonify({"detail": f"Imputation failed: {e}"}), 400

# ----------------------------
# Local Dev Entrypoint
# ----------------------------
# Local dev: python main.py
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000, debug=True)