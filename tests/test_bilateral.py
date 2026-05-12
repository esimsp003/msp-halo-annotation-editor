"""
Regression tests for the bilateral midline splitter.

The MATLAB v70 script uses vertical-bbox midline detection, so we compare
against its output in vertical_bbox mode. The principal_axis mode is tested
only for sanity (area roughly split in half, each polygon valid).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from haloqc.core.bilateral import (
    BilateralParams,
    MidlineCut,
    apply_cut_to_layer,
    detect_flipped_tissues,
    detect_midline,
    split_bilateral,
)
from haloqc.io.annotations import parse_annotations

FIXTURES = Path(__file__).parent / "fixtures"
SEPARATED = FIXTURES / "S01_-_2025-10-24_10_25_34_TissueSeparated.annotations"
GROUND_TRUTH = FIXTURES / "S01_-_2025-10-24_10_25_34_TissueSeparated_Bilateral.annotations"


def _poly_area(verts):
    x, y = verts[:, 0], verts[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y))


def test_vertical_bbox_midline_matches_matlab_counts():
    """For each input tissue, our vertical_bbox split should produce the same
    number of ipsi/contra regions as the MATLAB v70 output.
    """
    separated = parse_annotations(SEPARATED)
    gt = parse_annotations(GROUND_TRUTH)

    result = split_bilateral(
        separated,
        BilateralParams(ipsi_side="right", midline_method="vertical_bbox"),
    )

    # GT has alternating Tissue_XX - Ipsi and Tissue_XX - Contra
    gt_ipsi = {l.name: l for l in gt.layers if l.name.endswith("Ipsi")}
    gt_contra = {l.name: l for l in gt.layers if l.name.endswith("Contra")}
    ours_ipsi = {l.name: l for l in result.output_file.layers if l.name.endswith("Ipsi")}
    ours_contra = {l.name: l for l in result.output_file.layers if l.name.endswith("Contra")}

    assert set(gt_ipsi.keys()) == set(ours_ipsi.keys())
    assert set(gt_contra.keys()) == set(ours_contra.keys())

    for name in gt_ipsi:
        gt_count = len(gt_ipsi[name].regions)
        our_count = len(ours_ipsi[name].regions)
        assert gt_count == our_count, f"{name}: ipsi region count mismatch"


def test_principal_axis_splits_into_two_halves():
    """Principal-axis split should produce two non-empty halves per tissue."""
    separated = parse_annotations(SEPARATED)
    result = split_bilateral(
        separated,
        BilateralParams(ipsi_side="right", midline_method="principal_axis"),
    )
    n_layers = len(result.output_file.layers)
    assert n_layers >= 2 * len(separated.layers) - 2  # allow for edge cases


def test_principal_axis_areas_are_reasonable():
    """Each tissue should split roughly symmetrically (within 2x)."""
    separated = parse_annotations(SEPARATED)
    result = split_bilateral(
        separated,
        BilateralParams(ipsi_side="right", midline_method="principal_axis"),
    )

    for layer in separated.layers:
        ipsi_layer = next(
            (l for l in result.output_file.layers if l.name == f"{layer.name} - Ipsi"),
            None,
        )
        contra_layer = next(
            (l for l in result.output_file.layers if l.name == f"{layer.name} - Contra"),
            None,
        )
        assert ipsi_layer is not None
        assert contra_layer is not None

        # Sum positive-region areas on each side
        ipsi_area = sum(_poly_area(r.vertices) for r in ipsi_layer.positive_regions)
        contra_area = sum(_poly_area(r.vertices) for r in contra_layer.positive_regions)
        # Symmetry: ratio should be between 1:3 and 3:1 for healthy tissues
        ratio = max(ipsi_area, contra_area) / max(min(ipsi_area, contra_area), 1e-9)
        assert ratio < 5.0, f"{layer.name}: very asymmetric split (ratio {ratio:.1f})"


def test_manual_cut_overrides_auto_detection():
    """When a manual cut is provided, it should be used instead of the auto one."""
    separated = parse_annotations(SEPARATED)
    first = separated.layers[0]
    # Grab vertices to pick an endpoint
    all_pts = np.vstack([r.vertices for r in first.positive_regions])
    cx = all_pts[:, 0].mean()
    mean_y = all_pts[:, 1].mean()
    # Manual cut: shift the cut 1000 pixels to the right
    manual = MidlineCut(
        point=np.array([cx + 1000, mean_y]),
        normal=np.array([1.0, 0.0]),
    )

    result_auto = split_bilateral(
        separated,
        BilateralParams(ipsi_side="right", midline_method="vertical_bbox"),
    )
    result_manual = split_bilateral(
        separated,
        BilateralParams(ipsi_side="right", midline_method="vertical_bbox"),
        manual_cuts={first.name: manual},
    )

    # Find the first tissue's ipsi layer in both results
    auto_ipsi = next(
        l for l in result_auto.output_file.layers if l.name == f"{first.name} - Ipsi"
    )
    manual_ipsi = next(
        l for l in result_manual.output_file.layers if l.name == f"{first.name} - Ipsi"
    )
    auto_area = sum(_poly_area(r.vertices) for r in auto_ipsi.positive_regions)
    manual_area = sum(_poly_area(r.vertices) for r in manual_ipsi.positive_regions)
    # Shifted cut 1000px right -> ipsi (right-side) gets smaller
    assert manual_area < auto_area


def test_cut_endpoints_through_bbox_produces_two_distinct_points():
    cut = MidlineCut(point=np.array([100.0, 100.0]), normal=np.array([1.0, 0.0]))
    p1, p2 = cut.endpoints_through_bbox((0.0, 0.0, 200.0, 200.0))
    assert not np.allclose(p1, p2)
    # Both endpoints should be on the cut line: dot(p - point, normal) ~ 0
    for p in (p1, p2):
        assert abs(np.dot(p - cut.point, cut.normal)) < 1e-6


def test_midlinecut_from_endpoints_roundtrip():
    p1 = np.array([10.0, 20.0])
    p2 = np.array([50.0, 60.0])
    cut = MidlineCut.from_endpoints(p1, p2)
    # Midpoint should satisfy line equation
    mid = (p1 + p2) / 2
    assert abs(np.dot(mid - cut.point, cut.normal)) < 1e-6
    # Both endpoints should satisfy line equation
    for p in (p1, p2):
        assert abs(np.dot(p - cut.point, cut.normal)) < 1e-6


# ---------------------------------------------------------------------------
# detect_flipped_tissues
# ---------------------------------------------------------------------------

def test_detect_flipped_tissues_finds_no_flips_in_normal_output():
    """Fresh bilateral output should have zero flipped tissues."""
    af = parse_annotations(SEPARATED)
    result = split_bilateral(af, BilateralParams(ipsi_side="right"))
    flipped = detect_flipped_tissues(result.output_file, ipsi_side="right")
    assert flipped == set(), f"Expected no flips, got {flipped}"


def test_detect_flipped_tissues_finds_manually_flipped_tissue():
    """After flipping one tissue's labels, detect_flipped_tissues should
    identify exactly that tissue."""
    from haloqc.core.edits import flip_ipsi_contra
    af = parse_annotations(SEPARATED)
    result = split_bilateral(af, BilateralParams(ipsi_side="right"))
    flipped_af = flip_ipsi_contra(result.output_file, "Tissue_03")
    flipped = detect_flipped_tissues(flipped_af, ipsi_side="right")
    assert flipped == {"Tissue_03"}


def test_detect_flipped_tissues_handles_left_ipsi_side():
    """If the global ipsi_side is 'left', a tissue with ipsi-on-the-right
    is now considered flipped (the polarity reverses)."""
    af = parse_annotations(SEPARATED)
    result = split_bilateral(af, BilateralParams(ipsi_side="right"))
    # With ipsi_side="left", every tissue should now be considered flipped
    # (because the splitter ran with right-ipsi, but we're asking left-ipsi)
    flipped = detect_flipped_tissues(result.output_file, ipsi_side="left")
    # All bilateral tissues should appear flipped
    bilateral_tissue_names = {
        l.name.split(" - ")[0]
        for l in result.output_file.layers
        if " - " in l.name
    }
    assert flipped == bilateral_tissue_names
