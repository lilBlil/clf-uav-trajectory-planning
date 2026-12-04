"""Evaluate voxel lookup on paired continuous points at several map resolutions."""

import csv
from dataclasses import replace
import gzip
from time import perf_counter

import numpy as np

from .fingerprint import FingerprintMap
from .geometry import Geometry
from .positioning import Positioning
from .radio import Radio


REGIONS = ("open", "shadow_boundary")


def _sample_regions(config, geometry, rng, samples, probe_m):
    scene, motion = config["scene"], config["motion"]
    lower = geometry.origin.copy()
    upper = lower + geometry.extent
    lower[2], upper[2] = scene["flight_height_min_m"], scene["flight_height_max_m"]
    starts = np.asarray([task["start_m"] for task in config.tasks[1:]])
    probes = np.concatenate((np.eye(3), -np.eye(3))) * probe_m
    groups = {name: np.empty((0, 3)) for name in REGIONS}
    for _ in range(32):
        points = rng.uniform(lower, upper, size=(max(4096, 8 * samples), 3))
        safe = np.ones(len(points), dtype=bool)
        for low, high in zip(geometry.building_low, geometry.building_high, strict=True):
            gap = np.maximum(np.maximum(low - points, points - high), 0)
            safe &= (np.linalg.norm(gap, axis=1) >= scene["building_clearance_m"] - geometry.tolerance)
            safe &= ~(gap <= geometry.inflation + geometry.tolerance).all(axis=1)
        for peer in starts:
            safe &= np.linalg.norm(points - peer, axis=1) >= motion["min_separation_m"] + geometry.tolerance
        points = points[safe]
        los = geometry.line_of_sight(points)
        nearby = np.clip(points[:, None, :] + probes, lower, upper)
        neighbor_los = geometry.line_of_sight(nearby.reshape(-1, 3)).reshape(len(points), len(probes), los.shape[1])
        boundary = (los[:, None, :] != neighbor_los).any(axis=(1, 2))
        masks = (~boundary & los.any(axis=1), boundary)
        for name, mask in zip(REGIONS, masks, strict=True):
            needed = samples - len(groups[name])
            groups[name] = np.concatenate((groups[name], points[mask][:needed]))
        if all(len(points) == samples for points in groups.values()):
            return groups
    counts = {name: len(points) for name, points in groups.items()}
    raise ValueError(f"Insufficient continuous validation points for {scene.get('layout_id')}: {counts}")


def _lookup(config, edge, points, reference_load):
    scene = {**config["scene"], "voxel_edge_m": edge}
    variant = replace(config, parameters={**config.parameters, "scene": scene})
    started = perf_counter()
    geometry = Geometry(variant, build_adjacency=False)
    radio = Radio(variant, geometry)
    positioning = Positioning(variant, radio)
    offline = FingerprintMap.build(variant, geometry, radio, positioning)
    build = {"build_seconds": perf_counter() - started, "feasible_voxels": len(geometry.positions)}

    ijk = np.floor((points - geometry.origin) / edge).astype(int)
    inside = ((ijk >= 0) & (ijk < geometry.shape)).all(axis=1)
    ids = np.full(len(points), -1)
    ids[inside] = geometry.ids[tuple(ijk[inside].T)]
    represented = ids >= 0
    values = np.full((len(points), 2), np.nan)
    values[represented, 0] = radio.preview(offline.gains[ids[represented]], -1, reference_load)
    values[represented, 1] = offline.peb_m[ids[represented]]
    return build, values


def _threshold_result(predicted, reference):
    predicted_count, reference_count = int(predicted.sum()), int(reference.sum())
    false_pass = int((predicted & ~reference).sum())
    missed_pass = int((~predicted & reference).sum())
    return {
        "predicted_pass_samples": predicted_count, "reference_pass_samples": reference_count,
        "false_pass_samples": false_pass, "missed_pass_samples": missed_pass,
        "false_pass_rate": false_pass / predicted_count if predicted_count else None,
        "missed_pass_rate": missed_pass / reference_count if reference_count else None,
    }


def _score(reference, lookup, common, rate_limit, peb_limit):
    actual_rate, actual_peb = reference.T
    lookup_rate, lookup_peb = lookup.T
    rate_pass, peb_pass = lookup_rate >= rate_limit, lookup_peb <= peb_limit
    actual_rate_pass, actual_peb_pass = actual_rate >= rate_limit, actual_peb <= peb_limit
    represented = ~np.isnan(lookup_rate)
    finite_peb = np.isfinite(actual_peb) & np.isfinite(lookup_peb)
    predicted_joint = rate_pass & peb_pass
    actual_joint = actual_rate_pass & actual_peb_pass
    return {
        "samples": len(reference), "represented_samples": int(represented.sum()),
        "reference_pass_without_voxel_samples": int((actual_joint & ~represented).sum()),
        "joint": _threshold_result(predicted_joint, actual_joint),
        "communication": _threshold_result(rate_pass, actual_rate_pass),
        "localization": _threshold_result(peb_pass, actual_peb_pass),
        "common_lookup_samples": int(common.sum()),
        "joint_on_common_lookup": _threshold_result(predicted_joint[common], actual_joint[common]),
        "rate_mae_mbps": float(np.mean(np.abs(lookup_rate[represented] - actual_rate[represented])) / 1e6)
        if represented.any() else None,
        "peb_mae_m": float(np.mean(np.abs(lookup_peb[finite_peb] - actual_peb[finite_peb]))) if finite_peb.any() else None,
        "jointly_finite_peb_samples": int(finite_peb.sum()),
    }


def _scores(references, predictions, limits):
    common_lookup = {region: np.logical_and.reduce([~np.isnan(groups[region][:, 0]) for groups in predictions.values()])
                     for region in REGIONS}
    return {edge: {region: _score(references[region], groups[region], common_lookup[region], *limits)
                   for region in REGIONS} for edge, groups in predictions.items()}


def validate_resolutions(cities, settings, output):
    edges = [float(edge) for edge in settings["voxel_edges_m"]]
    samples, probe = settings["samples_per_group_per_map"], float(settings["shadow_probe_m"])
    if not cities or samples <= 0 or not np.isfinite(probe) or probe <= 0:
        raise ValueError("Map validation requires cities, positive sample counts and a positive shadow probe")
    if len(edges) < 2 or len(set(edges)) != len(edges) or not all(np.isfinite(edge) and edge > 0 for edge in edges):
        raise ValueError("Map validation requires distinct positive voxel edges")
    fingerprint = next(iter(cities.values()))["fingerprint"]
    limits = (fingerprint["required_rate_bps"], fingerprint["required_peb_m"])
    seeds = np.random.SeedSequence(settings["seed"]).spawn(len(cities))
    reports, all_references = {}, {region: [] for region in REGIONS}
    all_predictions = {edge: {region: [] for region in REGIONS} for edge in edges}
    with gzip.open(output / "samples.csv.gz", "wt", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("map", "region", "sample", "x_m", "y_m", "z_m", "voxel_edge_m", "reference_rate_bps",
                         "reference_peb_m", "lookup_rate_bps", "lookup_peb_m"))
        for (city, config), seed in zip(cities.items(), seeds, strict=True):
            geometry = Geometry(config, build_adjacency=False)
            radio = Radio(config, geometry)
            positioning = Positioning(config, radio)
            groups = _sample_regions(config, geometry, np.random.default_rng(seed), samples, probe)
            peers = config.tasks[1:]
            peer_gains, _ = radio.link_gains(np.asarray([task["start_m"] for task in peers]).reshape(-1, 3))
            peer_active = np.asarray([task["start_m"] != task["goal_m"] for task in peers], dtype=bool)
            reference_load = radio.loads(radio.associate(peer_gains, peer_active))
            points = np.concatenate(list(groups.values()))
            gains, los = radio.link_gains(points)
            reference = np.column_stack((radio.preview(gains, -1, reference_load), positioning.pebs(points, gains, los)))
            references = dict(zip(REGIONS, np.split(reference, [samples]), strict=True))
            builds, predictions = {}, {}
            for edge in edges:
                builds[edge], values = _lookup(config, edge, points, reference_load)
                predictions[edge] = dict(zip(REGIONS, np.split(values, [samples]), strict=True))
                for region, lookup in predictions[edge].items():
                    all_predictions[edge][region].append(lookup)
                    rows = zip(groups[region], references[region], lookup, strict=True)
                    for index, (point, actual, predicted) in enumerate(rows):
                        writer.writerow((city, region, index, *point, edge, *actual,
                                         *(None if np.isnan(value) else value for value in predicted)))
            for region in REGIONS:
                all_references[region].append(references[region])
            reports[city] = {
                "reference_load": reference_load.tolist(),
                "resolutions": {edge: {**builds[edge], "regions": scores}
                                for edge, scores in _scores(references, predictions, limits).items()},
            }
    pooled = _scores({region: np.concatenate(rows) for region, rows in all_references.items()},
                     {edge: {region: np.concatenate(rows) for region, rows in groups.items()}
                      for edge, groups in all_predictions.items()}, limits)
    return {
        "seed": settings["seed"], "samples_per_region_per_map": samples, "shadow_probe_m": probe,
        "required_rate_bps": limits[0], "required_peb_m": limits[1], "voxel_edges_m": edges,
        "maps": reports,
        "pooled_resolutions": {edge: {
            "regions": scores,
            "mean_build_seconds": float(np.mean([report["resolutions"][edge]["build_seconds"] for report in reports.values()])),
            "mean_feasible_voxels": float(np.mean([report["resolutions"][edge]["feasible_voxels"] for report in reports.values()])),
        } for edge, scores in pooled.items()},
    }
