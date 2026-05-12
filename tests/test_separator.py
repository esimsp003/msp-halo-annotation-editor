"""
Regression tests for the tissue separator.

Uses the S01 example files from the user's lab as ground truth. The MATLAB
v12 script produced the `_TissueSeparated.annotations` file; our port should
produce groups with the same geometry (same set of positive regions per
group, same set of negatives attached to each positive).

We compare *group membership* rather than layer ordering because the exact
ordering output depends on grid detection parameters that are user-tunable
and have known edge-cases when the group count doesn't match the forced grid.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from haloqc.io.annotations import parse_annotations
from haloqc.core.separator import SeparatorParams, separate_tissues

FIXTURES = Path(__file__).parent / "fixtures"
INPUT = FIXTURES / "S01_-_2025-10-24_10_25_34.annotations"
GROUND_TRUTH = FIXTURES / "S01_-_2025-10-24_10_25_34_TissueSeparated.annotations"


def _pos_centroid(regions):
    pos = [r for r in regions if not r.is_negative]
    return np.mean([r.vertices.mean(axis=0) for r in pos], axis=0)


def test_parse_input():
    af = parse_annotations(INPUT)
    assert len(af.layers) == 1
    layer = af.layers[0]
    assert layer.name == "TISSUE"
    positives = [r for r in layer.regions if not r.is_negative]
    negatives = [r for r in layer.regions if r.is_negative]
    assert len(positives) == 6
    assert len(negatives) == 26


def test_separation_group_count_matches_gt():
    af = parse_annotations(INPUT)
    params = SeparatorParams(
        expected_tissues=8,
        grid_forcing="4x2",
        merge_distance_microns=400.0,
        microns_per_pixel=0.5,
    )
    result = separate_tissues(af, params)
    gt = parse_annotations(GROUND_TRUTH)
    assert len(result.groups) == len(gt.layers) == 6


def test_separation_groups_match_gt_by_centroid():
    """The set of (centroid, negative_count) tuples must match GT exactly.

    This tolerates labeling order differences but ensures the actual
    grouping decisions are identical to the MATLAB reference.
    """
    af = parse_annotations(INPUT)
    params = SeparatorParams(
        expected_tissues=8,
        grid_forcing="4x2",
        merge_distance_microns=400.0,
        microns_per_pixel=0.5,
    )
    result = separate_tissues(af, params)
    gt = parse_annotations(GROUND_TRUTH)

    def fingerprint(regions):
        c = _pos_centroid(regions)
        n_neg = sum(1 for r in regions if r.is_negative)
        # Round centroid to 1 pixel to avoid float comparison issues
        return (int(round(c[0])), int(round(c[1])), n_neg)

    ours = sorted(fingerprint(g.regions) for g in result.groups)
    theirs = sorted(fingerprint(l.regions) for l in gt.layers)
    assert ours == theirs


def test_all_negatives_accounted_for():
    """Every input negative region must end up in exactly one output group."""
    af = parse_annotations(INPUT)
    params = SeparatorParams(
        expected_tissues=8,
        grid_forcing="4x2",
        merge_distance_microns=400.0,
        microns_per_pixel=0.5,
    )
    result = separate_tissues(af, params)

    input_negs = sum(1 for r in af.layers[0].regions if r.is_negative)
    output_negs = sum(len(g.negative_regions) for g in result.groups)
    assert input_negs == output_negs == 26


def test_every_positive_has_its_own_group():
    """With 6 well-separated positives and 400um threshold, no merging."""
    af = parse_annotations(INPUT)
    params = SeparatorParams(
        expected_tissues=8,
        grid_forcing="4x2",
        merge_distance_microns=400.0,
        microns_per_pixel=0.5,
    )
    result = separate_tissues(af, params)

    for g in result.groups:
        assert len(g.positive_regions) == 1, "No merging expected on this sample"


def test_reading_order_labeling():
    """Tissues are labeled in reading order: top-left first, bottom-right last."""
    af = parse_annotations(INPUT)
    params = SeparatorParams(
        expected_tissues=8,
        grid_forcing="4x2",
        merge_distance_microns=400.0,
        microns_per_pixel=0.5,
    )
    result = separate_tissues(af, params)

    # Top row should come before bottom row
    centroids = [g.tissue_centroid for g in result.groups]
    top_row_y = np.mean([c[1] for c in centroids[:3]])
    bot_row_y = np.mean([c[1] for c in centroids[3:]])
    assert top_row_y < bot_row_y

    # Within each row, tissues should be sorted left-to-right
    top_xs = [c[0] for c in centroids[:3]]
    assert top_xs == sorted(top_xs)
    bot_xs = [c[0] for c in centroids[3:]]
    assert bot_xs == sorted(bot_xs)
