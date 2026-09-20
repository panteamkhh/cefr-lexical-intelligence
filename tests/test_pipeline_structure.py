"""Tests that the end-to-end pipeline in main.py is wired up correctly."""

import main


def test_every_pipeline_phase_script_exists():
    for label, script_name in main.PIPELINE_PHASES:
        assert (main.SRC_DIR / script_name).is_file(), f"{label}: missing {script_name}"


def test_phase_scripts_are_unique():
    scripts = [script_name for _, script_name in main.PIPELINE_PHASES]
    assert len(scripts) == len(set(scripts))


def test_expected_number_of_phases():
    # Phases 1-6 and 8 are pipeline steps; Phase 7 (search) is run directly.
    assert len(main.PIPELINE_PHASES) == 7


def test_phase_labels_are_unique():
    labels = [label for label, _ in main.PIPELINE_PHASES]
    assert len(labels) == len(set(labels))
