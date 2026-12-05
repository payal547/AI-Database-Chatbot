"""Tests for LAN IPv4 auto-detection, startup URL display, and LAN CORS handling."""

from pathlib import Path
import socket

from fastapi.testclient import TestClient
import pytest

from app.core.config import Settings
from app.core.network import (
    _is_usable_lan_ipv4,
    build_server_urls,
    detect_lan_ipv4,
    format_startup_urls_banner,
)
from app.main import create_app


def test_usable_lan_ipv4_filters_loopback_link_local_and_unspecified() -> None:
    assert _is_usable_lan_ipv4("127.0.0.1") is False
    assert _is_usable_lan_ipv4("0.0.0.0") is False
    assert _is_usable_lan_ipv4("169.254.10.20") is False
    assert _is_usable_lan_ipv4("not-an-ip") is False
    assert _is_usable_lan_ipv4("192.168.1.42") is True
    assert _is_usable_lan_ipv4("172.16.13.39") is True


def test_hostname_fallback_deprioritizes_virtual_dot_one_bridge(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("app.core.network._detect_via_route_probe", lambda: None)
    fake_infos = [
        (socket.AF_INET, socket.SOCK_DGRAM, 0, "", ("192.168.56.1", 0)),
        (socket.AF_INET, socket.SOCK_DGRAM, 0, "", ("192.168.1.25", 0)),
    ]
    monkeypatch.setattr("app.core.network.socket.getaddrinfo", lambda *_args, **_kwargs: fake_infos)

    assert detect_lan_ipv4() == "192.168.1.25"


def test_build_urls_and_startup_banner_formatting() -> None:
    local_url, net_url = build_server_urls(8000, lan_ip="192.168.1.25")
    assert local_url == "http://127.0.0.1:8000"
    assert net_url == "http://192.168.1.25:8000"

    banner = format_startup_urls_banner(8000, bind_host="0.0.0.0", lan_ip="192.168.1.25")
    assert "0.0.0.0:8000" in banner
    assert "Local URL:   http://127.0.0.1:8000" in banner
    assert "Network URL: http://192.168.1.25:8000" in banner

    offline_banner = format_startup_urls_banner(8000, bind_host="0.0.0.0", lan_ip=None)
    assert "Local URL:   http://127.0.0.1:8000" in offline_banner
    assert "Unavailable" in offline_banner


def test_app_prints_startup_urls_and_allows_lan_cors_origin(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr("app.main.detect_lan_ipv4", lambda: "192.168.1.88")
    settings = Settings(app_host="0.0.0.0", app_port=8000, log_dir=tmp_path / "logs")
    app = create_app(settings=settings, include_console_logs=True)

    with TestClient(app) as client:
        resp = client.get("/api/health", headers={"Origin": "http://192.168.1.88:8000"})
        assert resp.status_code == 200
        assert resp.headers.get("access-control-allow-origin") == "http://192.168.1.88:8000"

    captured = capsys.readouterr().out
    assert "Local URL:   http://127.0.0.1:8000" in captured
    assert "Network URL: http://192.168.1.88:8000" in captured
