"""Static security and frontend serving verification tests."""

from pathlib import Path
import re

from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import PROJECT_ROOT, create_app


def test_env_example_has_no_real_secrets_and_gitignore_protects_env() -> None:
    env_example = (PROJECT_ROOT / ".env.example").read_text(encoding="utf-8")
    for line in env_example.splitlines():
        if line.strip().startswith("GEMINI_API_KEY="):
            assert line.strip() == "GEMINI_API_KEY="
        if line.strip().startswith("DATABASE_URI="):
            assert line.strip() == "DATABASE_URI="

    assert not re.search(r"AIza[0-9A-Za-z\-_]{16,}", env_example)
    assert not re.search(r"AQ\.[0-9A-Za-z\-_.]{16,}", env_example)

    gitignore = (PROJECT_ROOT / ".gitignore").read_text(encoding="utf-8")
    gitignore_lines = {line.strip() for line in gitignore.splitlines()}
    assert ".env" in gitignore_lines
    assert "logs/" in gitignore_lines
    assert "*.log" in gitignore_lines
    assert "*.log.*" in gitignore_lines


def test_frontend_assets_serve_cleanly_without_secrets(tmp_path: Path) -> None:
    app = create_app(settings=Settings(log_dir=tmp_path / "logs"), include_console_logs=False)
    with TestClient(app) as client:
        index_resp = client.get("/")
        css_resp = client.get("/static/styles.css")
        js_resp = client.get("/static/app.js")

    assert index_resp.status_code == 200
    assert "badge-chatbot" in index_resp.text
    assert css_resp.status_code == 200
    assert js_resp.status_code == 200

    for text in (index_resp.text, js_resp.text):
        assert "GEMINI_API_KEY" not in text
        assert "AIza" not in text
        assert "AQ." not in text
        assert "generativelanguage.googleapis.com" not in text
