"""
Regression tests for per-layer LineColor assignment.

HALO uses the LineColor attribute to render annotation outlines. If every
layer gets the same color, they all show as red in HALO. We want:

1. Each tissue in the separator output to have a distinct LineColor.
2. Bilateral ipsi and contra of the same tissue to be visually related
   (same hue, different lightness) but distinct colors.
3. Different tissues' ipsi colors to be clearly distinguishable from each
   other and from ALL contra colors.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from haloqc.core.bilateral import BilateralParams, split_bilateral
from haloqc.core.colors import (
    halo_int_to_rgb,
    halo_line_color_for_layer,
    rgb_for_layer,
    rgb_to_halo_int,
)
from haloqc.core.separator import (
    SeparatorParams,
    separate_tissues,
    separation_to_annotation_file,
)
from haloqc.io.annotations import parse_annotations, write_annotations

FIXTURES = Path(__file__).parent / "fixtures"
INPUT = FIXTURES / "S01_-_2025-10-24_10_25_34.annotations"


def test_halo_int_roundtrip():
    """rgb_to_halo_int and halo_int_to_rgb are inverse."""
    for rgb in [(0, 0, 0), (255, 255, 255), (254, 11, 27), (77, 255, 188)]:
        v = rgb_to_halo_int(*rgb)
        assert halo_int_to_rgb(v) == rgb


def test_halo_decodes_input_red():
    """The default HALO red in our fixture file decodes to a bright red."""
    # 1772542 is what we see in fresh HALO exports - should unpack to ~red
    r, g, b = halo_int_to_rgb(1772542)
    assert r > 200
    assert g < 50
    assert b < 50


def test_each_tissue_gets_distinct_color():
    """Separator output has a unique LineColor per tissue layer."""
    af = parse_annotations(INPUT)
    params = SeparatorParams(
        expected_tissues=6,
        grid_forcing="3x2",
        merge_distance_microns=400.0,
        microns_per_pixel=0.5,
    )
    result = separate_tissues(af, params)
    out_file = separation_to_annotation_file(result)

    colors = [l.line_color for l in out_file.layers]
    assert len(colors) == len(set(colors)), (
        f"Expected all distinct, got {colors}"
    )


def test_ipsi_contra_share_hue_differ_in_lightness(tmp_path):
    """For each tissue, ipsi and contra should be the same hue at different lightness."""
    af = parse_annotations(INPUT)
    params = SeparatorParams(
        expected_tissues=6,
        grid_forcing="3x2",
        merge_distance_microns=400.0,
        microns_per_pixel=0.5,
    )
    result = separate_tissues(af, params)
    separated = separation_to_annotation_file(result)
    bilateral = split_bilateral(separated, BilateralParams())

    # Collect ipsi/contra pairs
    for base_layer in separated.layers:
        base = base_layer.name
        ipsi = next(
            (l for l in bilateral.output_file.layers if l.name == f"{base} - Ipsi"),
            None,
        )
        contra = next(
            (l for l in bilateral.output_file.layers if l.name == f"{base} - Contra"),
            None,
        )
        assert ipsi is not None and contra is not None

        ipsi_rgb = halo_int_to_rgb(int(ipsi.line_color))
        contra_rgb = halo_int_to_rgb(int(contra.line_color))

        # Ipsi should be lighter (higher sum of RGB components)
        assert sum(ipsi_rgb) > sum(contra_rgb), (
            f"{base}: expected ipsi lighter than contra, "
            f"got ipsi={ipsi_rgb}, contra={contra_rgb}"
        )

        # Same hue means the relative proportions of R/G/B should be similar.
        # Check the dominant channel is the same.
        assert ipsi_rgb.index(max(ipsi_rgb)) == contra_rgb.index(max(contra_rgb)), (
            f"{base}: hue mismatch - ipsi peak channel differs from contra"
        )


def test_bilateral_output_all_distinct_colors():
    """Every layer in the bilateral output has a unique LineColor."""
    af = parse_annotations(INPUT)
    params = SeparatorParams(
        expected_tissues=6,
        grid_forcing="3x2",
        merge_distance_microns=400.0,
        microns_per_pixel=0.5,
    )
    result = separate_tissues(af, params)
    separated = separation_to_annotation_file(result)
    bilateral = split_bilateral(separated, BilateralParams())

    colors = [l.line_color for l in bilateral.output_file.layers]
    assert len(colors) == len(set(colors))
    # 6 tissues x 2 sides = 12 layers
    assert len(colors) == 12


def test_written_output_has_correct_colors(tmp_path):
    """Writing to disk and reading back preserves the distinct LineColors."""
    af = parse_annotations(INPUT)
    params = SeparatorParams(
        expected_tissues=6,
        grid_forcing="3x2",
        merge_distance_microns=400.0,
        microns_per_pixel=0.5,
    )
    result = separate_tissues(af, params)
    out_file = separation_to_annotation_file(result)

    out_path = tmp_path / "test_output.annotations"
    write_annotations(out_file, out_path)
    text = out_path.read_text()

    # All 6 LineColor values should appear in the written file
    written_colors = re.findall(r'LineColor="(\d+)"', text)
    assert len(written_colors) == 6
    assert len(set(written_colors)) == 6
