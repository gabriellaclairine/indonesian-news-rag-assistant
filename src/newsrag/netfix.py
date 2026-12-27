"""Use the operating system certificate store for HTTPS (needed behind some corporate or antivirus proxies)."""
from __future__ import annotations


def use_system_certs() -> bool:
    try:
        import truststore

        truststore.inject_into_ssl()
        return True
    except Exception:
        return False
