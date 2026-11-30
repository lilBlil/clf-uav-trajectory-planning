"""Generate a structured random urban layout from the baseline neighborhood statistics."""

import numpy as np


def structured_random_buildings(scene, layout):
    """Adapt Saboor and Vinogradov's SRU footprint model to rectangular parcels."""
    rng = np.random.default_rng(layout["footprint_seed"])
    buildings = scene["buildings"]
    count = scene["building_count"]
    parcels = np.asarray(scene["building_grid_shape"])
    extent = np.asarray(scene["area_m"][:2])
    street = layout["minimum_street_width_m"]
    capacity = extent / parcels - street
    if (count != len(buildings) or count != parcels.prod() or street <= 0 or (capacity <= 0).any()):
        raise ValueError("The structured layout requires one building per parcel and enough space for streets")

    # Pair opposite area deviations to retain the exact target coverage in a finite map.
    deviations = rng.uniform(0, 0.4, count // 2)
    area_factors = np.concatenate((1 + deviations, 1 - deviations, np.ones(count % 2)))
    rng.shuffle(area_factors)
    areas = (scene["building_coverage_ratio"] * extent.prod() / count) * area_factors
    side = np.sqrt(areas)
    min_factor = np.maximum(0.5, side / capacity[1])
    max_factor = np.minimum(1.5, capacity[0] / side)
    if (min_factor > max_factor).any():
        raise ValueError("The target footprints do not fit inside the configured parcels")
    width = side * rng.uniform(min_factor, max_factor)
    sizes = np.column_stack((width, areas / width))

    origin = np.asarray(scene["grid_origin_m"][:2])
    xy = np.asarray([row["center_m"][:2] for row in buildings])
    parcel_ids = np.floor((xy - origin) / (extent / parcels)).astype(int)
    if (parcel_ids < 0).any() or (parcel_ids >= parcels).any() or len(np.unique(parcel_ids, axis=0)) != count:
        raise ValueError("Expected one baseline building in each parcel")
    centers = origin + (parcel_ids + 0.5) * (extent / parcels)
    centers += rng.uniform(-0.5, 0.5, centers.shape) * np.maximum(capacity - sizes, 0)

    heights = np.array([row["size_m"][2] for row in buildings])
    if "height_seed" in layout:
        height_rng = np.random.default_rng(layout["height_seed"])
        scale = np.full(count, scene["building_height_rayleigh_scale_m"])
        if bounds := layout.get("highrise_district_m"):
            bounds = np.asarray(bounds, dtype=float)
            if bounds.shape != (2, 2) or not np.isfinite(bounds).all():
                raise ValueError("High-rise district bounds must be two horizontal coordinates")
            low, high = bounds
            if (low < origin).any() or (high > origin + extent).any() or (low >= high).any():
                raise ValueError("High-rise district bounds must lie within the horizontal map")
            inside = ((centers >= low) & (centers < high)).all(axis=1)
            scale[inside] = layout["highrise_height_scale_m"]
        lower = scene["building_height_lower_m"]
        upper = scene["building_height_upper_m"]
        survival_lower = np.exp(-0.5 * (lower / scale) ** 2)
        survival_upper = np.exp(-0.5 * (upper / scale) ** 2)
        survival = height_rng.uniform(survival_upper, survival_lower)
        heights = scale * np.sqrt(-2 * np.log(survival))

    generated = []
    for row, xy, size, height in zip(buildings, centers, sizes, heights.tolist(), strict=True):
        generated.append({**row, "center_m": [*xy.tolist(), height / 2],
                          "size_m": [*size.tolist(), height]})
    result = {**scene, "building_generation": "structured_random_urban", "buildings": generated,
              "building_footprint_seed": layout["footprint_seed"], "minimum_street_width_m": street}
    result.pop("building_footprint_m", None)
    return result
