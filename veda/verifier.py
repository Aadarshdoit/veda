import hashlib
from pathlib import Path

from .models import VerifierResult
from .security import is_protected_name

_MAX_REPORT_BYTES = 65536


class Verifier:
    def verify_report(
        self, workspace: Path, expected_content: str
    ) -> VerifierResult:
        failures: list[str] = []
        evidence: dict[str, object] = {}

        root = workspace.resolve()
        report = root / "PROJECT_SUMMARY.md"
        evidence["path"] = "PROJECT_SUMMARY.md"
        if report.is_symlink():
            failures.append("PROJECT_SUMMARY.md is a symbolic link")
        elif not report.exists():
            failures.append("PROJECT_SUMMARY.md does not exist")
        elif not report.is_file():
            failures.append("PROJECT_SUMMARY.md is not a regular file")
        elif is_protected_name(report.name):
            failures.append("PROJECT_SUMMARY.md is unexpectedly protected")
        else:
            try:
                expected_bytes = expected_content.encode("utf-8")
                actual_size = report.stat().st_size
            except OSError as exc:
                failures.append(f"could not inspect PROJECT_SUMMARY.md: {exc}")
            else:
                evidence["size"] = actual_size
                evidence["expected_size"] = len(expected_bytes)
                evidence["expected_sha256"] = hashlib.sha256(
                    expected_bytes
                ).hexdigest()
                if len(expected_bytes) > _MAX_REPORT_BYTES:
                    failures.append("generated report exceeds the size limit")
                elif actual_size > _MAX_REPORT_BYTES:
                    failures.append("report exceeds the size limit")
                elif actual_size > len(expected_bytes):
                    failures.append("report size exceeds generated content")
                else:
                    try:
                        with report.open("rb") as file:
                            actual_bytes = file.read(len(expected_bytes) + 1)
                    except OSError as exc:
                        failures.append(f"could not read PROJECT_SUMMARY.md: {exc}")
                    else:
                        if len(actual_bytes) != actual_size:
                            failures.append("report changed while being verified")
                        evidence["sha256"] = hashlib.sha256(
                            actual_bytes
                        ).hexdigest()
                        if actual_bytes != expected_bytes:
                            failures.append(
                                "report content differs from generated content"
                            )

        return VerifierResult(
            success=not failures,
            evidence=evidence,
            failures=failures,
        )
