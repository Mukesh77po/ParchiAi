"""Configuration loading and placeholder-pricing safety checks."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
PRICING_PATH = ROOT / "config" / "pricing.yaml"
SETTINGS_PATH = ROOT / "config" / "settings.yaml"
PLACEHOLDER_NOTICE = "PLACEHOLDER PRICING — NOT REPORTABLE"


def load_yaml(path: str | Path) -> dict[str, Any]:
    with Path(path).open(encoding="utf-8") as stream:
        value = yaml.safe_load(stream)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a YAML mapping in {path}")
    return value


def load_pricing(path: str | Path = PRICING_PATH, *, enforce: bool = True) -> dict[str, Any]:
    pricing = load_yaml(path)
    placeholders = find_placeholders(pricing)
    if enforce and placeholders and os.getenv("ALLOW_PLACEHOLDER_PRICING") != "1":
        raise RuntimeError(
            "Pricing contains TBD values; set ALLOW_PLACEHOLDER_PRICING=1 to run "
            f"with {PLACEHOLDER_NOTICE}. Unset values: {', '.join(placeholders)}"
        )
    pricing["_placeholder_paths"] = placeholders
    pricing["_placeholder_pricing"] = bool(placeholders)
    return pricing


def load_settings(path: str | Path = SETTINGS_PATH) -> dict[str, Any]:
    return load_yaml(path)


def resolve_profile(
    profile: str,
    *,
    disable: list[str] | tuple[str, ...] | set[str] | None = None,
    settings: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return an isolated profile config with requested ablations applied.

    `PARCHIAI_DISABLE` (or the shorter `DISABLE`) accepts comma-separated
    ablation names, matching the CLI's `--disable` switches.
    """
    settings = settings or load_settings()
    profiles = settings.get("profiles", {})
    if profile not in profiles:
        raise ValueError(f"Unknown profile {profile!r}; choose from {', '.join(profiles)}")
    resolved = dict(profiles[profile])
    env_switches = os.getenv("PARCHIAI_DISABLE", os.getenv("DISABLE", ""))
    requested = set(disable or ())
    requested.update(part.strip() for part in env_switches.split(",") if part.strip())
    aliases = {
        "cache": "no_cache",
        "rerank": "no_rerank",
        "router": "no_router",
        "compression": "no_compression",
        "history": "full_history",
    }
    ablations = settings.get("ablations", {})
    for switch in requested:
        name = aliases.get(switch, switch)
        if name not in ablations:
            raise ValueError(f"Unknown disable switch {switch!r}; use cache, rerank, router, compression, or history")
        resolved.update(ablations[name])
    resolved["_profile_name"] = profile
    resolved["_disabled"] = sorted(requested)
    return resolved


def find_placeholders(value: Any, prefix: str = "") -> list[str]:
    found: list[str] = []
    if isinstance(value, dict):
        for key, child in value.items():
            if str(key).startswith("_"):
                continue
            found.extend(find_placeholders(child, f"{prefix}.{key}" if prefix else str(key)))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            found.extend(find_placeholders(child, f"{prefix}[{index}]"))
    elif isinstance(value, str) and value.strip().upper() == "TBD":
        found.append(prefix)
    return found


def pricing_notice(pricing: dict[str, Any]) -> str:
    return PLACEHOLDER_NOTICE if pricing.get("_placeholder_pricing") else ""
