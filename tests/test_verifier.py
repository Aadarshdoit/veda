from pathlib import Path

from veda.verifier import Verifier


def test_verifier_accepts_exact_report(tmp_path: Path) -> None:
    content = "# Veda Project Summary\n"
    (tmp_path / "PROJECT_SUMMARY.md").write_bytes(content.encode("utf-8"))
    result = Verifier().verify_report(tmp_path, content)
    assert result.success
    assert result.evidence["size"] == len(content.encode("utf-8"))


def test_verifier_rejects_content_mismatch(tmp_path: Path) -> None:
    (tmp_path / "PROJECT_SUMMARY.md").write_bytes(b"wrong")
    result = Verifier().verify_report(tmp_path, "# right\n")
    assert not result.success
    assert "differs" in result.failures[0]


def test_verifier_reports_actual_size_for_oversized_report(
    tmp_path: Path,
) -> None:
    report = tmp_path / "PROJECT_SUMMARY.md"
    report.write_bytes(b"x" * 200_000)

    result = Verifier().verify_report(tmp_path, "")

    assert not result.success
    assert result.evidence["size"] == 200_000
    assert "report exceeds the size limit" in result.failures


def test_verifier_rejects_report_symlink(tmp_path: Path) -> None:
    target = tmp_path / "other.md"
    target.write_text("expected", encoding="utf-8")
    report = tmp_path / "PROJECT_SUMMARY.md"
    try:
        report.symlink_to(target)
    except (OSError, NotImplementedError):
        import pytest

        pytest.skip("symlink creation is not supported")

    result = Verifier().verify_report(tmp_path, "expected")
    assert not result.success
    assert "PROJECT_SUMMARY.md is a symbolic link" in result.failures
