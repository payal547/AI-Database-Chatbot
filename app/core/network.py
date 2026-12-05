"""Network interface helpers for LAN IPv4 auto-detection and startup URL formatting."""

import ipaddress
import socket

_ROUTE_PROBE_TARGETS: tuple[tuple[str, int], ...] = (
    ("10.255.255.255", 1),
    ("192.0.2.1", 80),
    ("8.8.8.8", 80),
)


def _is_usable_lan_ipv4(raw_ip: str | None) -> bool:
    """Return True only when raw_ip is a routable non-loopback, non-link-local IPv4 address."""
    if not raw_ip:
        return False
    try:
        addr = ipaddress.IPv4Address(raw_ip.strip())
    except ValueError:
        return False
    return not (
        addr.is_loopback
        or addr.is_link_local
        or addr.is_unspecified
        or addr.is_multicast
        or addr.is_reserved
    )


def _detect_via_route_probe() -> str | None:
    """Ask the OS routing table which IPv4 interface handles outbound LAN/WAN traffic."""
    for target_host, target_port in _ROUTE_PROBE_TARGETS:
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
                sock.settimeout(0.3)
                sock.connect((target_host, target_port))
                local_ip = sock.getsockname()[0]
                if _is_usable_lan_ipv4(local_ip):
                    return local_ip
        except OSError:
            continue
    return None


def _detect_via_hostname() -> str | None:
    """Fallback LAN IPv4 detection via hostname resolution when offline."""
    try:
        infos = socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET)
    except OSError:
        return None

    candidates: list[str] = []
    for info in infos:
        ip_str = str(info[4][0])
        if _is_usable_lan_ipv4(ip_str) and ip_str not in candidates:
            candidates.append(ip_str)

    if not candidates:
        return None

    def _priority(ip_str: str) -> tuple[int, int]:
        addr = ipaddress.IPv4Address(ip_str)
        # Prefer private RFC1918 addresses and deprioritize common virtual bridge .1 addresses
        is_private = 0 if addr.is_private else 1
        is_bridge_dot_one = 1 if ip_str.endswith(".1") else 0
        return (is_private, is_bridge_dot_one)

    candidates.sort(key=_priority)
    return candidates[0]


def detect_lan_ipv4() -> str | None:
    """Automatically detect the machine's active LAN IPv4 address without hardcoding."""
    return _detect_via_route_probe() or _detect_via_hostname()


def build_server_urls(port: int, *, lan_ip: str | None = None) -> tuple[str, str | None]:
    """Build (local_url, network_url) for the configured server port."""
    local_url = f"http://127.0.0.1:{port}"
    network_url = f"http://{lan_ip}:{port}" if lan_ip else None
    return local_url, network_url


def format_startup_urls_banner(
    port: int,
    *,
    bind_host: str = "0.0.0.0",
    lan_ip: str | None = None,
) -> str:
    """Format a clear terminal startup banner displaying Local and Network URLs."""
    local_url, network_url = build_server_urls(port, lan_ip=lan_ip)
    network_line = network_url or "Unavailable (no active LAN IPv4 address detected)"
    return (
        "\n"
        "============================================================\n"
        f"  AI Database Chatbot server listening on {bind_host}:{port}\n"
        f"  Local URL:   {local_url}\n"
        f"  Network URL: {network_line}\n"
        "============================================================"
    )
