"""Default counting engine: distance-transform + watershed.

Pipeline per spot: color-agnostic foreground mask -> distance transform ->
peak-local-max seeds -> watershed split -> count regions. Touching colonies are
separated by the watershed; dense clumps that resist splitting are corrected by
``area / mean-colony-area``; confluent spots are flagged ``tntc``; blank spots
``empty``.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from scipy import ndimage as ndi
from skimage.feature import peak_local_max
from skimage.measure import regionprops
from skimage.segmentation import watershed

from bacounter import segment
from bacounter.counting.base import CountingMethod, Param, register_method
from bacounter.model import CountResult


@register_method
class WatershedMethod(CountingMethod):
    name = "watershed"
    description = (
        "Threshold + distance-transform + watershed. Splits touching colonies, "
        "estimates dense clumps by area, flags TNTC/empty."
    )

    def parameter_schema(self) -> list[Param]:
        return [
            Param("sensitivity", "Sensitivity", "float", 1.0, min=0.2, max=3.0, step=0.1,
                  help="Segmentation threshold scale (>1 stricter, <1 looser)."),
            Param("min_deltae", "Min colour diff", "float", 6.0, min=0.0, max=30.0, step=1.0,
                  help="LAB deltaE floor; higher ignores faint spots."),
            Param("min_distance", "Min colony spacing (px)", "int", 0, min=0, max=200,
                  help="Peak separation; 0 = auto from estimated colony size."),
            Param("tntc_coverage", "TNTC coverage", "float", 0.55, min=0.1, max=1.0, step=0.05,
                  help="Foreground fraction above which the spot is flagged TNTC."),
        ]

    def count(
        self,
        spot_image: np.ndarray,
        mask: Optional[np.ndarray] = None,
        params: Optional[dict] = None,
    ) -> CountResult:
        p = self.merged_params(params)
        if mask is None:
            mask = segment.foreground_mask(
                spot_image, min_deltae=p["min_deltae"], sensitivity=p["sensitivity"]
            )

        cov = segment.coverage(mask)
        stats = {"coverage": cov}

        if mask.sum() == 0:
            return CountResult(count=0, method=self.name, params=p,
                               flags=["empty"], area_stats=stats)

        mean_area = segment.estimate_colony_area(mask)
        stats["mean_colony_area"] = mean_area
        stats["total_area"] = float(mask.sum())

        # Confluent growth: don't pretend to resolve individuals.
        if cov >= p["tntc_coverage"]:
            est = int(round(mask.sum() / mean_area)) if mean_area > 0 else 0
            return CountResult(count=max(est, 0), method=self.name, params=p,
                               flags=["tntc"], area_stats=stats)

        distance = ndi.distance_transform_edt(mask)
        if p["min_distance"] and int(p["min_distance"]) > 0:
            min_dist = int(p["min_distance"])
        else:
            radius = np.sqrt(mean_area / np.pi) if mean_area > 0 else 3.0
            min_dist = max(2, int(round(radius * 1.1)))

        coords = peak_local_max(
            distance, min_distance=min_dist, labels=mask, exclude_border=False
        )
        if coords.shape[0] == 0:
            markers, _ = ndi.label(mask)
        else:
            markers = np.zeros(mask.shape, dtype=int)
            markers[tuple(coords.T)] = np.arange(1, coords.shape[0] + 1)

        labels_ws = watershed(-distance, markers, mask=mask)

        min_region = max(3.0, 0.25 * mean_area if mean_area > 0 else 3.0)
        points: list[tuple[float, float]] = []
        count = 0
        for region in regionprops(labels_ws):
            if region.area < min_region:
                continue
            cy, cx = region.centroid
            points.append((float(cx), float(cy)))
            # Clump correction: a region several colonies wide holds several CFUs.
            n_est = max(1, int(round(region.area / mean_area))) if mean_area > 0 else 1
            count += n_est

        return CountResult(points=points, count=count, method=self.name,
                           params=p, area_stats=stats)
