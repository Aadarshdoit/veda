import hashlib

from veda.models import ToolObservation
from veda.report import ReportBuilder


def test_report_builder_uses_only_observed_values() -> None:
    observations = [
        ToolObservation(
            step_name="List",
            tool="list_files",
            success=True,
            evidence={
                "workspace": "/authorized/workspace",
                "entries": ["pyproject.toml", "src"],
                "entry_count": 2,
                "protected_entries_omitted": 3,
            },
        ),
        ToolObservation(
            step_name="Read",
            tool="read_text",
            success=True,
            evidence={
                "path": "pyproject.toml",
                "size": 123,
                "sha256": "observed-hash",
                "text": (
                    "[project]\n"
                    'name = "veda"\n'
                    'description = "Test description"\n'
                    'requires-python = ">=3.11,<4"\n'
                ),
            },
        ),
    ]

    report = ReportBuilder().build(observations)
    assert report is not None
    assert "Visible permitted entries: 2" in report
    assert "Protected entries omitted: 3" in report
    assert "Project name: veda" in report
    expected_hash = hashlib.sha256(
        observations[1].evidence["text"].encode("utf-8")
    ).hexdigest()
    assert expected_hash in report
    assert "observed-hash" not in report


def test_report_builder_does_not_claim_missing_listing() -> None:
    observations = [
        ToolObservation(
            step_name="Read",
            tool="read_text",
            success=False,
            error="file missing",
        )
    ]
    assert ReportBuilder().build(observations) is None


def test_report_builder_requires_metadata_file_observation() -> None:
    observations = [
        ToolObservation(
            step_name="List",
            tool="list_files",
            success=True,
            evidence={
                "workspace": "/authorized/workspace",
                "entries": ["notes.txt"],
                "protected_entries_omitted": 0,
            },
        ),
        ToolObservation(
            step_name="Read",
            tool="read_text",
            success=True,
            evidence={
                "path": "notes.txt",
                "text": '[project]\nname="fabricated"\n',
            },
        ),
    ]

    assert ReportBuilder().build(observations) is None


def test_report_builder_escapes_untrusted_metadata_and_file_names() -> None:
    observations = [
        ToolObservation(
            step_name="List",
            tool="list_files",
            success=True,
            evidence={
                "workspace": "/authorized/workspace",
                "entries": ["safe`name\n# forged heading"],
                "protected_entries_omitted": 0,
            },
        ),
        ToolObservation(
            step_name="Read",
            tool="read_text",
            success=True,
            evidence={
                "path": "pyproject.toml",
                "text": (
                    "[project]\n"
                    'name = "veda`\\n# forged heading"\n'
                    'description = "<img src=x onerror=alert(1)>"\n'
                ),
            },
        ),
    ]

    report = ReportBuilder().build(observations)
    assert report is not None
    assert "\n# forged heading" not in report
    assert "\\`" in report
    assert "<img" not in report


def test_report_builder_handles_invalid_project_metadata_shape() -> None:
    observations = [
        ToolObservation(
            step_name="List",
            tool="list_files",
            success=True,
            evidence={
                "workspace": "/authorized/workspace",
                "entries": [],
                "protected_entries_omitted": 0,
            },
        ),
        ToolObservation(
            step_name="Read",
            tool="read_text",
            success=True,
            evidence={
                "path": "pyproject.toml",
                "text": 'project = "wrong shape"\n',
            },
        ),
    ]
    report = ReportBuilder().build(observations)
    assert report is not None
    assert "Project metadata section was invalid." in report
