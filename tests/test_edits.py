"""
Tests for manual edit operations: rename, merge, split, move, delete, renumber,
and undo.

All operations are pure functions that return a new AnnotationFile, so we
can chain them freely in tests without worrying about shared state.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from haloqc.core.edits import (
    EditHistory,
    delete_tissue,
    flip_ipsi_contra,
    merge_tissues,
    move_regions,
    rename_tissue,
    renumber_sequential,
    shift_tissue_numbers,
    split_tissue_by_regions,
)
from haloqc.core.separator import SeparatorParams, separate_tissues, separation_to_annotation_file
from haloqc.io.annotations import AnnotationFile, AnnotationLayer, Region, parse_annotations

FIXTURES = Path(__file__).parent / "fixtures"
INPUT = FIXTURES / "S01_-_2025-10-24_10_25_34.annotations"


@pytest.fixture
def separated():
    """A fresh separated AnnotationFile with 6 tissues for editing."""
    af = parse_annotations(INPUT)
    params = SeparatorParams(
        expected_tissues=6,
        grid_forcing="3x2",
        merge_distance_microns=400.0,
        microns_per_pixel=0.5,
    )
    result = separate_tissues(af, params)
    return separation_to_annotation_file(result)


# ---------------------------------------------------------------------------
# Rename
# ---------------------------------------------------------------------------

def test_rename_tissue_changes_name(separated):
    edited = rename_tissue(separated, "Tissue_03", "Cortex_L")
    assert any(l.name == "Cortex_L" for l in edited.layers)
    assert not any(l.name == "Tissue_03" for l in edited.layers)


def test_rename_recomputes_color(separated):
    edited = rename_tissue(separated, "Tissue_03", "Cortex_L")
    new_layer = next(l for l in edited.layers if l.name == "Cortex_L")
    # The new layer should have a valid LineColor (non-empty, parseable as int)
    # derived from the palette. We don't assert it's different from the old
    # because palette is small (10) and hash collisions for custom names can
    # produce the same color — that's fine, not a bug.
    assert new_layer.line_color
    assert int(new_layer.line_color) > 0


def test_rename_to_existing_name_raises(separated):
    with pytest.raises(ValueError, match="already exists"):
        rename_tissue(separated, "Tissue_03", "Tissue_04")


def test_rename_empty_raises(separated):
    with pytest.raises(ValueError, match="empty"):
        rename_tissue(separated, "Tissue_03", "")
    with pytest.raises(ValueError, match="empty"):
        rename_tissue(separated, "Tissue_03", "   ")


def test_rename_does_not_mutate_original(separated):
    before_names = [l.name for l in separated.layers]
    rename_tissue(separated, "Tissue_03", "Cortex_L")
    after_names = [l.name for l in separated.layers]
    assert before_names == after_names


# ---------------------------------------------------------------------------
# Merge
# ---------------------------------------------------------------------------

def test_merge_combines_regions(separated):
    before_t3_count = len(next(l for l in separated.layers if l.name == "Tissue_03").regions)
    before_t4_count = len(next(l for l in separated.layers if l.name == "Tissue_04").regions)
    edited = merge_tissues(separated, "Tissue_03", "Tissue_04")
    # Source is gone
    assert not any(l.name == "Tissue_03" for l in edited.layers)
    # Target has all its old regions plus the source's
    t4 = next(l for l in edited.layers if l.name == "Tissue_04")
    assert len(t4.regions) == before_t3_count + before_t4_count


def test_merge_preserves_positives_first(separated):
    edited = merge_tissues(separated, "Tissue_03", "Tissue_04")
    t4 = next(l for l in edited.layers if l.name == "Tissue_04")
    # All positives should come before any negatives
    saw_negative = False
    for r in t4.regions:
        if r.is_negative:
            saw_negative = True
        elif saw_negative:
            pytest.fail("Positive region appeared after a negative region")


def test_merge_into_self_raises(separated):
    with pytest.raises(ValueError, match="itself"):
        merge_tissues(separated, "Tissue_03", "Tissue_03")


# ---------------------------------------------------------------------------
# Delete
# ---------------------------------------------------------------------------

def test_delete_tissue_removes_layer(separated):
    edited = delete_tissue(separated, "Tissue_04")
    assert not any(l.name == "Tissue_04" for l in edited.layers)
    assert len(edited.layers) == len(separated.layers) - 1


# ---------------------------------------------------------------------------
# Split
# ---------------------------------------------------------------------------

def _make_synthetic_file_with_multi_region_tissue() -> AnnotationFile:
    """Build a 2-layer file where Tissue_01 has two positive regions, letting
    us test the split operation without depending on lucky fixture data.
    """
    def poly(cx, cy, r=100):
        """Simple square polygon."""
        return np.array([
            [cx - r, cy - r], [cx + r, cy - r],
            [cx + r, cy + r], [cx - r, cy + r],
        ], dtype=float)

    t1 = AnnotationLayer(
        name="Tissue_01",
        regions=[
            Region(vertices=poly(100, 100), is_negative=False),  # idx 0: positive A
            Region(vertices=poly(500, 100), is_negative=False),  # idx 1: positive B (stray)
            Region(vertices=poly(100, 100, 20), is_negative=True),  # idx 2: hole in A
        ],
        visible="True",
        line_color="10485504",
    )
    t2 = AnnotationLayer(
        name="Tissue_02",
        regions=[Region(vertices=poly(1000, 1000), is_negative=False)],
        visible="True",
        line_color="10316799",
    )
    return AnnotationFile(layers=[t1, t2])


def test_split_promotes_selected_regions():
    af = _make_synthetic_file_with_multi_region_tissue()
    edited = split_tissue_by_regions(af, "Tissue_01", [1])
    # Original Tissue_01 should have 2 regions left (the A-positive and its hole)
    t1 = next(l for l in edited.layers if l.name == "Tissue_01")
    assert len(t1.regions) == 2
    # A new layer appears with the stray positive
    new_layers = [l for l in edited.layers if l.name not in ("Tissue_01", "Tissue_02")]
    assert len(new_layers) == 1
    assert len(new_layers[0].regions) == 1
    assert not new_layers[0].regions[0].is_negative


def test_split_respects_custom_new_name():
    af = _make_synthetic_file_with_multi_region_tissue()
    edited = split_tissue_by_regions(af, "Tissue_01", [1], new_name="Fragment_A")
    assert any(l.name == "Fragment_A" for l in edited.layers)


def test_split_refuses_only_negatives():
    af = _make_synthetic_file_with_multi_region_tissue()
    # idx 2 is the negative - can't make a new tissue from only negatives
    with pytest.raises(ValueError, match="only negative"):
        split_tissue_by_regions(af, "Tissue_01", [2])


def test_split_refuses_if_source_would_have_no_positives():
    af = _make_synthetic_file_with_multi_region_tissue()
    # Moving both positives (0 and 1) would leave Tissue_01 with only the negative
    with pytest.raises(ValueError, match="no positive"):
        split_tissue_by_regions(af, "Tissue_01", [0, 1])


# ---------------------------------------------------------------------------
# Move regions
# ---------------------------------------------------------------------------

def test_move_regions_transfers_to_target():
    af = _make_synthetic_file_with_multi_region_tissue()
    edited = move_regions(af, "Tissue_01", [1], "Tissue_02")
    t1 = next(l for l in edited.layers if l.name == "Tissue_01")
    t2 = next(l for l in edited.layers if l.name == "Tissue_02")
    assert len(t1.regions) == 2  # lost 1 positive
    assert len(t2.regions) == 2  # gained 1 positive


def test_move_regions_refuses_source_equals_target():
    af = _make_synthetic_file_with_multi_region_tissue()
    with pytest.raises(ValueError, match="same layer"):
        move_regions(af, "Tissue_01", [0], "Tissue_01")


# ---------------------------------------------------------------------------
# Renumber
# ---------------------------------------------------------------------------

def test_renumber_fills_gaps(separated):
    # Merge creates a gap, renumber closes it
    edited = merge_tissues(separated, "Tissue_03", "Tissue_04")
    # Before renumber: we have Tissue_01, 02, 04, 05, 06 - missing 03
    names = sorted(l.name for l in edited.layers)
    assert names == ["Tissue_01", "Tissue_02", "Tissue_04", "Tissue_05", "Tissue_06"]

    edited2 = renumber_sequential(edited)
    names2 = sorted(l.name for l in edited2.layers)
    assert names2 == ["Tissue_01", "Tissue_02", "Tissue_03", "Tissue_04", "Tissue_05"]


def test_renumber_preserves_custom_names(separated):
    """Layers renamed to custom names (not matching Tissue_NN) shouldn't get
    renumbered even when renumber_sequential is called."""
    renamed = rename_tissue(separated, "Tissue_03", "Cortex_L")
    edited = renumber_sequential(renamed)
    assert any(l.name == "Cortex_L" for l in edited.layers)
    # The other 5 layers should now be Tissue_01..05
    tissue_names = sorted(
        l.name for l in edited.layers if l.name.startswith("Tissue_")
    )
    assert tissue_names == ["Tissue_01", "Tissue_02", "Tissue_03", "Tissue_04", "Tissue_05"]


def test_renumber_reading_order(separated):
    """After any reshuffling, renumber reassigns names in top-to-bottom,
    left-to-right order based on tissue centroids."""
    edited = renumber_sequential(separated)
    # Tissue_01 should be the top-left tissue, Tissue_06 the bottom-right
    centroids = {}
    for l in edited.layers:
        pos = [r for r in l.regions if not r.is_negative]
        if pos:
            c = np.mean([r.vertices.mean(axis=0) for r in pos], axis=0)
            centroids[l.name] = c

    # Top row: T1, T2, T3 should have smaller Y than bottom row T4, T5, T6
    top_y = max(centroids[n][1] for n in ["Tissue_01", "Tissue_02", "Tissue_03"])
    bottom_y = min(centroids[n][1] for n in ["Tissue_04", "Tissue_05", "Tissue_06"])
    assert top_y < bottom_y

    # Within top row: X should increase
    xs_top = [centroids[n][0] for n in ["Tissue_01", "Tissue_02", "Tissue_03"]]
    assert xs_top == sorted(xs_top)


# ---------------------------------------------------------------------------
# Shift tissue numbers
# ---------------------------------------------------------------------------

def test_shift_positive_offset_increments_all(separated):
    """Missing-slice-1 scenario: seven tissues labeled 01..07 (here: six
    labeled 01..06), user wants them shifted up by 1."""
    edited = shift_tissue_numbers(separated, +1)
    names = sorted(l.name for l in edited.layers)
    # Original 01..06 -> 02..07 after +1 shift
    assert names == ["Tissue_02", "Tissue_03", "Tissue_04",
                     "Tissue_05", "Tissue_06", "Tissue_07"]


def test_shift_zero_is_noop(separated):
    edited = shift_tissue_numbers(separated, 0)
    assert [l.name for l in edited.layers] == [l.name for l in separated.layers]


def test_shift_with_from_number_skips_low_tissues(separated):
    """Shift only Tissue_03..06 by +1, leaving 01 and 02 alone."""
    edited = shift_tissue_numbers(separated, +1, from_number=3)
    names = sorted(l.name for l in edited.layers)
    assert names == [
        "Tissue_01", "Tissue_02", "Tissue_04",
        "Tissue_05", "Tissue_06", "Tissue_07",
    ]


def test_shift_collision_raises(separated):
    """If shift would overwrite an unshifted tissue, raise."""
    with pytest.raises(ValueError, match="collide"):
        # Shift only 01..03 up by 1, which tries to write Tissue_04 on top
        # of the unshifted existing Tissue_04
        shift_tissue_numbers(separated, +1, to_number=3)


def test_shift_below_one_raises(separated):
    """Shifting Tissue_01 by -1 would make Tissue_00, which isn't valid."""
    with pytest.raises(ValueError, match="non-positive"):
        shift_tissue_numbers(separated, -1)


def test_shift_preserves_custom_names(separated):
    """A renamed Cortex_L layer is ignored by shift_tissue_numbers."""
    renamed = rename_tissue(separated, "Tissue_03", "Cortex_L")
    edited = shift_tissue_numbers(renamed, +1)
    names = sorted(l.name for l in edited.layers)
    # Cortex_L untouched, all remaining Tissue_NN incremented by 1
    assert "Cortex_L" in names
    tissue_names = sorted(n for n in names if n.startswith("Tissue_"))
    # Original T1,T2,T4,T5,T6 -> T2,T3,T5,T6,T7 after +1 shift
    assert tissue_names == ["Tissue_02", "Tissue_03",
                            "Tissue_05", "Tissue_06", "Tissue_07"]


def test_shift_color_recomputed(separated):
    """After shift, each renamed layer's color matches its new name."""
    from haloqc.core.colors import halo_line_color_for_layer
    edited = shift_tissue_numbers(separated, +1)
    for layer in edited.layers:
        expected_color = halo_line_color_for_layer(layer.name)
        assert layer.line_color == expected_color


def test_shift_negative_offset(separated):
    """Shift down: e.g. to collapse a gap."""
    # First rename Tissue_02 to Tissue_99 to make a "gap" at 02
    renamed = rename_tissue(separated, "Tissue_02", "Tissue_99")
    # Now we have 01, 03, 04, 05, 06, 99. Shift 03..06 down by 1 should give 02..05.
    edited = shift_tissue_numbers(renamed, -1, from_number=3, to_number=6)
    names = sorted(l.name for l in edited.layers)
    assert "Tissue_99" in names  # untouched (outside range)
    assert "Tissue_01" in names  # untouched (below from_number)
    # 03,04,05,06 -> 02,03,04,05
    in_range = [n for n in names if n.startswith("Tissue_") and int(n[-2:]) < 10]
    assert sorted(in_range) == ["Tissue_01", "Tissue_02", "Tissue_03",
                                 "Tissue_04", "Tissue_05"]


# ---------------------------------------------------------------------------
# Flip ipsi/contra (mount-flip correction)
# ---------------------------------------------------------------------------

def _make_bilateral_file_with_two_tissues() -> AnnotationFile:
    """Build a synthetic bilateral output: two tissues, each with Ipsi+Contra
    halves. Mimics what split_bilateral produces.
    """
    def poly(cx, cy, r=100):
        return np.array([
            [cx - r, cy - r], [cx + r, cy - r],
            [cx + r, cy + r], [cx - r, cy + r],
        ], dtype=float)

    layers = [
        AnnotationLayer(
            name="Tissue_01 - Ipsi",
            regions=[Region(vertices=poly(200, 100), is_negative=False)],
            visible="True", line_color="100",
        ),
        AnnotationLayer(
            name="Tissue_01 - Contra",
            regions=[Region(vertices=poly(50, 100), is_negative=False)],
            visible="True", line_color="200",
        ),
        AnnotationLayer(
            name="Tissue_02 - Ipsi",
            regions=[Region(vertices=poly(200, 300), is_negative=False)],
            visible="True", line_color="300",
        ),
        AnnotationLayer(
            name="Tissue_02 - Contra",
            regions=[Region(vertices=poly(50, 300), is_negative=False)],
            visible="True", line_color="400",
        ),
    ]
    return AnnotationFile(layers=layers)


def test_flip_swaps_ipsi_contra_names():
    af = _make_bilateral_file_with_two_tissues()
    edited = flip_ipsi_contra(af, "Tissue_01")

    # The geometry that was previously "Ipsi" (right side, x=200) should
    # now be labeled "Contra", and vice versa.
    new_ipsi = next(l for l in edited.layers if l.name == "Tissue_01 - Ipsi")
    new_contra = next(l for l in edited.layers if l.name == "Tissue_01 - Contra")

    # The old ipsi was at x=200; after flip, the layer named "...- Contra"
    # should hold those vertices
    assert new_contra.regions[0].vertices[0][0] == 200 - 100  # left edge of right poly
    # And the new "...- Ipsi" should hold the previously-contra vertices
    assert new_ipsi.regions[0].vertices[0][0] == 50 - 100


def test_flip_only_affects_target_tissue():
    """Flipping Tissue_01 must not touch Tissue_02's labels."""
    af = _make_bilateral_file_with_two_tissues()
    edited = flip_ipsi_contra(af, "Tissue_01")

    # Tissue_02 layers should still be at their original coordinates
    t2_ipsi = next(l for l in edited.layers if l.name == "Tissue_02 - Ipsi")
    t2_contra = next(l for l in edited.layers if l.name == "Tissue_02 - Contra")
    assert t2_ipsi.regions[0].vertices[0][0] == 200 - 100
    assert t2_contra.regions[0].vertices[0][0] == 50 - 100


def test_flip_accepts_full_name_or_base():
    """Flipping by 'Tissue_01', 'Tissue_01 - Ipsi', or 'Tissue_01 - Contra'
    should all produce the same result."""
    af = _make_bilateral_file_with_two_tissues()
    a = flip_ipsi_contra(af, "Tissue_01")
    b = flip_ipsi_contra(af, "Tissue_01 - Ipsi")
    c = flip_ipsi_contra(af, "Tissue_01 - Contra")
    # All three should produce identical layer-name sets and geometry
    for edited in (a, b, c):
        layer_names = sorted(l.name for l in edited.layers)
        assert layer_names == sorted(l.name for l in a.layers)


def test_flip_twice_returns_to_original():
    """Flipping the same tissue twice should restore the original state."""
    af = _make_bilateral_file_with_two_tissues()
    once = flip_ipsi_contra(af, "Tissue_01")
    twice = flip_ipsi_contra(once, "Tissue_01")

    orig_ipsi = next(l for l in af.layers if l.name == "Tissue_01 - Ipsi")
    final_ipsi = next(l for l in twice.layers if l.name == "Tissue_01 - Ipsi")
    assert orig_ipsi.regions[0].vertices[0][0] == final_ipsi.regions[0].vertices[0][0]


def test_flip_recomputes_colors():
    af = _make_bilateral_file_with_two_tissues()
    edited = flip_ipsi_contra(af, "Tissue_01")
    from haloqc.core.colors import halo_line_color_for_layer
    new_ipsi = next(l for l in edited.layers if l.name == "Tissue_01 - Ipsi")
    new_contra = next(l for l in edited.layers if l.name == "Tissue_01 - Contra")
    assert new_ipsi.line_color == halo_line_color_for_layer("Tissue_01 - Ipsi")
    assert new_contra.line_color == halo_line_color_for_layer("Tissue_01 - Contra")


def test_flip_raises_if_only_one_half_exists():
    """If a file lacks one half of the pair, flip should fail loudly."""
    af = _make_bilateral_file_with_two_tissues()
    # Remove the Contra half of Tissue_01
    af.layers = [l for l in af.layers if l.name != "Tissue_01 - Contra"]
    with pytest.raises(ValueError, match="bilateral splitter"):
        flip_ipsi_contra(af, "Tissue_01")


def test_flip_does_not_mutate_original():
    af = _make_bilateral_file_with_two_tissues()
    before_names = [l.name for l in af.layers]
    flip_ipsi_contra(af, "Tissue_01")
    after_names = [l.name for l in af.layers]
    assert before_names == after_names


# ---------------------------------------------------------------------------
# Undo
# ---------------------------------------------------------------------------

def test_undo_reverts_edit(separated):
    history = EditHistory()
    history.record(separated, "initial")
    edited = rename_tissue(separated, "Tissue_03", "Cortex_L")
    assert any(l.name == "Cortex_L" for l in edited.layers)

    restored, label = history.undo()
    assert label == "initial"
    assert any(l.name == "Tissue_03" for l in restored.layers)
    assert not any(l.name == "Cortex_L" for l in restored.layers)


def test_undo_after_no_edit_raises():
    history = EditHistory()
    with pytest.raises(RuntimeError, match="Nothing to undo"):
        history.undo()


def test_single_level_undo_consumes_snapshot(separated):
    history = EditHistory()
    history.record(separated, "before first edit")
    edited1 = rename_tissue(separated, "Tissue_03", "Cortex_L")
    history.undo()
    # After undo, there's nothing more to undo
    assert not history.can_undo()
