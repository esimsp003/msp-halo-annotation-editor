"""
UI event-propagation tests.

These regression-guard the signal wiring from a mouse event all the way
through to the canvas's public signals. Previously a subtle bug - calling
.toPoint() on a QPoint (screenPos() already returns QPoint, not QPointF) -
silently swallowed every right-click and broke the entire edit context menu.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from PySide6.QtCore import QEvent, QPointF, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import QApplication

from haloqc.io.annotations import parse_annotations
from haloqc.ui.canvas import AnnotationCanvas

FIXTURES = Path(__file__).parent / "fixtures"
SEPARATED = FIXTURES / "S01_-_2025-10-24_10_25_34_TissueSeparated.annotations"


@pytest.fixture(scope="module")
def qt_app():
    app = QApplication.instance() or QApplication([])
    yield app


def _click_at_scene_point(canvas, scene_x, scene_y, button, event_type):
    """Synthesize a mouse event at a scene coordinate."""
    scene_pt = QPointF(scene_x, scene_y)
    view_pt = canvas.mapFromScene(scene_pt)
    ev = QMouseEvent(
        event_type, QPointF(view_pt),
        canvas.mapToGlobal(view_pt).toPointF(),
        button, button, Qt.NoModifier,
    )
    QApplication.sendEvent(canvas.viewport(), ev)


def _make_canvas_with_tissues(qt_app):
    af = parse_annotations(SEPARATED)
    canvas = AnnotationCanvas()
    canvas.set_slide_image(None, (200000, 100000))
    canvas.set_tissue_layers(af.layers)
    canvas.resize(800, 600)
    canvas.show()
    qt_app.processEvents()
    return canvas, af


def test_right_click_emits_signal_with_layer_name(qt_app):
    canvas, af = _make_canvas_with_tissues(qt_app)
    received = []
    canvas.tissue_right_clicked.connect(lambda name, pos: received.append(name))

    # Click at Tissue_01's centroid (26522, 18991)
    _click_at_scene_point(
        canvas, 26522, 18991,
        Qt.RightButton, QEvent.MouseButtonPress,
    )
    qt_app.processEvents()

    assert received == ["Tissue_01"]


def test_double_click_emits_signal_with_layer_name(qt_app):
    canvas, af = _make_canvas_with_tissues(qt_app)
    received = []
    canvas.tissue_double_clicked.connect(lambda name: received.append(name))

    _click_at_scene_point(
        canvas, 26522, 18991,
        Qt.LeftButton, QEvent.MouseButtonDblClick,
    )
    qt_app.processEvents()

    assert received == ["Tissue_01"]


def test_left_click_emits_clicked_not_right_clicked(qt_app):
    canvas, af = _make_canvas_with_tissues(qt_app)
    left = []
    right = []
    canvas.tissue_clicked.connect(lambda name: left.append(name))
    canvas.tissue_right_clicked.connect(lambda name, pos: right.append(name))

    _click_at_scene_point(
        canvas, 26522, 18991,
        Qt.LeftButton, QEvent.MouseButtonPress,
    )
    qt_app.processEvents()

    assert left == ["Tissue_01"]
    assert right == []


def test_merge_edit_via_separator_view_updates_canvas(qt_app, tmp_path):
    """Regression guard: silent AttributeError in dialog handling used to
    swallow every merge/split/move edit. This verifies the full path from
    _apply_edit → merge_tissues → _refresh_overlay produces a visible canvas
    update (tissue item count goes down after a merge).
    """
    import tempfile
    from haloqc.core.bilateral import BilateralParams
    from haloqc.core.edits import merge_tissues
    from haloqc.core.separator import SeparatorParams
    from haloqc.io.pairing import find_annotations, find_slide_sets, pair_files
    from haloqc.pipeline import run_separation_for_pair
    from haloqc.ui.input_panel import InputSelections
    from haloqc.ui.separator_view import SeparatorQCView

    annots = [
        a for a in find_annotations(FIXTURES)
        if "TissueSeparated" not in a.name and "Bilateral" not in a.name
    ]
    pairs = pair_files(annots, find_slide_sets(FIXTURES))
    sep_params = SeparatorParams(
        expected_tissues=6, grid_forcing="3x2",
        merge_distance_microns=400.0, microns_per_pixel=0.5,
    )
    samples = [
        run_separation_for_pair(p, sep_params, tmp_path) for p in pairs
    ]
    selections = InputSelections(
        annotation_paths=[p.annotation_path for p in pairs],
        images_folder=FIXTURES,
        separator_output_folder=tmp_path,
        bilateral_output_folder=tmp_path,
        append_stage_suffix=True,
        separator_params=sep_params, bilateral_params=BilateralParams(),
        qc_channel="Composite",
    )

    view = SeparatorQCView()
    view.set_selections(selections)
    view.load_samples(samples)

    # Canvas should show all 6 tissues initially
    assert len(view.canvas._tissue_items) == 6
    assert len(view.canvas._label_items) == 6
    labels_before = [lbl.text() for lbl in view.canvas._label_items]
    assert "Tissue_06" in labels_before

    # Simulate the merge via the same path _do_merge calls
    view._apply_edit(
        lambda af: merge_tissues(af, "Tissue_06", "Tissue_05"),
        label="test merge",
        renumber_after=True,
    )

    # Canvas should have dropped one tissue item AND one label
    assert len(view.canvas._tissue_items) == 5, (
        f"Expected 5 items after merge, got {len(view.canvas._tissue_items)}"
    )
    assert len(view.canvas._label_items) == 5, (
        f"Expected 5 labels after merge, got {len(view.canvas._label_items)}"
    )
    labels_after = [lbl.text() for lbl in view.canvas._label_items]
    assert "Tissue_06" not in labels_after, (
        "Tissue_06 label should have disappeared after merge + renumber"
    )

    # Tissue list sidebar should also be updated
    assert view.tissue_list.count() == 5
