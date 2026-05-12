# Tests

The unit tests in this directory rely on fixture files (proprietary NDPI/annotation data) that are not committed to this repository.

To run the tests on your own data, drop `.annotations`, `.ndpis`, and any associated
TIFF/JPEG files into `tests/fixtures/` and rename them to match the paths referenced
in `test_separator.py`, `test_bilateral.py`, etc.

Tests that don't require fixtures (e.g. `test_colors.py`, `test_edits.py` partial
coverage, `test_ui_interactions.py` partial coverage) will pass without them — but
the suite as a whole will fail at collection time without fixture files present.
