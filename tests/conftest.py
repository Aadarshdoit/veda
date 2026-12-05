import hashlib
from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def isolate_default_veda_memory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app_data = tmp_path.parent / "veda_test_local_app_data" / hashlib.sha256(
        str(tmp_path).encode("utf-8")
    ).hexdigest()[:16]
    monkeypatch.setenv(
        "LOCALAPPDATA", str(app_data)
    )
