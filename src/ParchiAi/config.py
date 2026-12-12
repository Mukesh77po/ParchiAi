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


def load_env_file(path: str | Path = ROOT / ".env") -> None:
    """Load simple KEY=value entries without overwriting the process environment."""
    env_path = Path(path)
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8-sig").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):].lstrip()
        key, separator, raw_value = line.partition("=")
        key = key.strip()
        if not separator or not key or not key.replace("_", "a").isalnum():
            continue
        value = raw_value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
            if raw_value.strip().startswith('"'):
                value = value.replace(r"\n", "\n").replace(r"\r", "\r").replace(r"\"", '"')
        else:
            value = value.split(" #", 1)[0].rstrip()
        os.environ.setdefault(key, value)


load_env_file()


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
        "tier0": "no_tier0",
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
            raise ValueError(
                f"Unknown disable switch {switch!r}; use tier0, cache, rerank, "
                "router, compression, or history"
            )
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
