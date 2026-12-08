"""Six fuel prediction metrics in volume units."""
from __future__ import annotations
import numpy as np

COLUMNS = ('rate_mae_lps', 'rate_rmse_lps', 'rate_mbe_lps',
           'volume_mae_l', 'volume_rmse_l', 'volume_wape_pct')


def metrics(rate, reference_rate, volume, reference_volume):
    """Micro averages over equally long windows, with pooled cumulative WAPE."""
    rate_error = np.asarray(rate, dtype=np.float64) - reference_rate
    vol_error = np.asarray(volume, dtype=np.float64) - reference_volume
    denominator = np.sum(reference_volume, dtype=np.float64)
    return dict(zip(COLUMNS, map(float, (
        np.mean(np.abs(rate_error)), np.sqrt(np.mean(rate_error**2)), np.mean(rate_error),
        np.mean(np.abs(vol_error)), np.sqrt(np.mean(vol_error**2)),
        100 * np.sum(np.abs(vol_error)) / denominator if denominator > 0 else np.nan,
    ))))

