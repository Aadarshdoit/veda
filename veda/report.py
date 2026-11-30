import hashlib
import html
import tomllib
import unicodedata

from .models import ToolObservation


def _markdown_text(value: str) -> str:
    normalized = "".join(
        " "
        if unicodedata.category(character) in {"Cc", "Cf", "Cs"}
        else character
        for character in value
    )
    normalized = " ".join(normalized.split())
    normalized = html.escape(normalized, quote=False)
    special = "\\`*_{}[]()#+-.!|>:"
    return "".join(
        f"\\{character}" if character in special else character
        for character in normalized
    )


class ReportBuilder:
    def build(self, observations: list[ToolObservation]) -> str | None:
        listing = next(
            (
                observation
                for observation in observations
                if observation.tool == "list_files" and observation.success
            ),
            None,
        )
        metadata = next(
            (
                observation
                for observation in observations
                if observation.tool == "read_text"
                and observation.success
                and observation.evidence.get("path") == "pyproject.toml"
            ),
            None,
        )

        if listing is None or metadata is None:
            return None

        listing_entries = listing.evidence.get("entries", [])
        if not isinstance(listing_entries, list) or not all(
            isinstance(entry, str) for entry in listing_entries
        ):
            return None
        entry_count = len(listing_entries)
        protected_omitted = listing.evidence.get(
            "protected_entries_omitted", 0
        )
        if type(protected_omitted) is not int or protected_omitted < 0:
            return None
        workspace = listing.evidence.get("workspace")
        if not isinstance(workspace, str):
            return None
        lines = [
            "# Veda Project Summary",
            "",
            "This report was generated from successful Veda workspace observations.",
            "",
            "## Workspace observation",
            f"- Workspace: {_markdown_text(workspace)}",
            f"- Visible permitted entries: {entry_count}",
            f"- Protected entries omitted: {protected_omitted}",
            "",
            "## Workspace entries",
        ]

        if isinstance(listing_entries, list) and listing_entries:
            for entry in listing_entries:
                lines.append(f"- {_markdown_text(entry)}")
        else:
            lines.append("- No permitted entries were observed.")

        lines.extend(["", "## Project metadata"])
        text = metadata.evidence.get("text")
        if not isinstance(text, str):
            return None
        try:
            parsed = tomllib.loads(text)
            project = parsed.get("project", {})
        except tomllib.TOMLDecodeError:
            project = None

        if not isinstance(project, dict):
            lines.append("- Project metadata section was invalid.")
        else:
            name = project.get("name")
            if isinstance(name, str):
                lines.append(f"- Project name: {_markdown_text(name)}")
            description = project.get("description")
            if isinstance(description, str):
                lines.append(f"- Description: {_markdown_text(description)}")
            python = project.get("requires-python")
            if isinstance(python, str):
                lines.append(
                    f"- Python requirement: {_markdown_text(python)}"
                )

        content = text.encode("utf-8")
        lines.extend(
            [
                f"- Metadata size: {len(content)} bytes",
                f"- Metadata SHA-256: `{hashlib.sha256(content).hexdigest()}`",
            ]
        )

        lines.extend(
            [
                "",
                "## Security note",
                "- Protected credentials, secrets, private keys and similar filenames are excluded.",
                "- Filename-based protection cannot guarantee detection of every secret.",
                "",
            ]
        )
        return "\n".join(lines)
