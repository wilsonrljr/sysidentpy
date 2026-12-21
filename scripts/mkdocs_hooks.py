"""MkDocs build hooks for SysIdentPy documentation."""

from __future__ import annotations

import logging
import os
from datetime import datetime, timedelta, timezone
from typing import Any, Dict

import requests

from sysidentpy import __version__ as _SYSIDENTPY_VERSION

_PEPY_URL = "https://api.pepy.tech/api/v2/projects/sysidentpy"


def _format_compact(value: float | None) -> str:
    """Return a short human-readable representation for download counts."""
    if value is None or value < 0:
        return "—"
    if value >= 1_000_000:
        return f"{value / 1_000_000:.1f}".rstrip("0").rstrip(".") + "M+"
    if value >= 1_000:
        return f"{value / 1_000:.1f}".rstrip("0").rstrip(".") + "K+"
    return f"{int(value)}"


def _fetch_pepy_stats(api_key: str | None) -> Dict[str, Any]:
    """Fetch download statistics from the PePy API."""
    stats: Dict[str, Any] = {
        "total_downloads": None,
        "downloads_month": None,
        "latest_version": None,
    }

    if not api_key:
        logging.info("PEPY_API_KEY not provided; skipping PePy stats fetch.")
        return stats

    headers = {"X-API-Key": api_key}

    try:
        response = requests.get(_PEPY_URL, headers=headers, timeout=10)
        if not response.ok:
            logging.warning("PePy API responded with status %s", response.status_code)
            return stats
        data = response.json()
    except requests.RequestException as exc:  # pragma: no cover - network error
        logging.warning("Unable to fetch PePy stats: %s", exc)
        return stats

    stats["total_downloads"] = data.get("total_downloads")
    downloads = data.get("downloads") or {}
    today = datetime.now(timezone.utc).date()
    start = (today - timedelta(days=30)).isoformat()
    end = today.isoformat()
    daily_downloads = [
        sum(counts.values()) for day, counts in downloads.items() if start <= day < end
    ]
    if daily_downloads:
        stats["downloads_month"] = sum(daily_downloads)
    versions = data.get("versions") or []
    if isinstance(versions, list) and versions:
        stats["latest_version"] = str(versions[-1])
    return stats


def on_config(config):
    """MkDocs hook executed once the configuration is loaded."""
    if "pepy_stats" not in config.extra:
        api_key = os.getenv("PEPY_API_KEY", "").strip()
        stats = _fetch_pepy_stats(api_key)
        stats["formatted_total"] = _format_compact(stats["total_downloads"])
        config.extra["pepy_stats"] = stats

    config.extra["sysidentpy_version"] = _SYSIDENTPY_VERSION
    config.extra.setdefault("pypi_version", _SYSIDENTPY_VERSION)
    latest_version = config.extra["pepy_stats"].get("latest_version")
    if latest_version:
        config.extra["latest_pypi_version"] = latest_version
    return config


def on_page_markdown(markdown, page, config, files):
    """Replace controlled documentation placeholders before rendering."""
    replacements = {
        "{{ sysidentpy_version }}": config.extra.get(
            "sysidentpy_version", _SYSIDENTPY_VERSION
        ),
        "{{ pypi_version }}": config.extra.get("pypi_version", _SYSIDENTPY_VERSION),
    }
    for placeholder, value in replacements.items():
        markdown = markdown.replace(placeholder, str(value))
    return markdown


def on_post_template(output, template_name, config):
    """Keep the English 404 page when building the other languages."""
    if template_name == "404.html" and config.theme["language"] != "en":
        return ""
    return output
