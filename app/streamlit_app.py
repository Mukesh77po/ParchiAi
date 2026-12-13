"""ParchiAi local reimbursement assistant — Streamlit presentation layer."""
from __future__ import annotations

import html
import json
import os
import sys
import uuid
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import httpx
import streamlit as st
from ParchiAi.config import load_pricing, load_settings
from ParchiAi.types import STAGES, fmt_money

API_URL = os.getenv("PARCHIAI_API_URL", "http://127.0.0.1:8000").rstrip("/")
OUT_DIR = ROOT / "out"
CITY_OPTIONS = [
    "Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Chennai", "Pune",
    "Kolkata", "Ahmedabad", "Jaipur", "Lucknow", "Kochi", "Indore",
]
POLICY_VERSION = str(load_settings().get("policy_version", "v1.0"))
_COST_BUDGET_INR = float(load_pricing(enforce=False)["cost_budget_inr"])


def _request(method: str, path: str, **kwargs):
    with httpx.Client(timeout=90.0) as client:
        response = client.request(method, f"{API_URL}{path}", **kwargs)
    response.raise_for_status()
    return response.json()


def _start_new_conversation(initial_prompt: str | None = None) -> None:
    st.session_state.session_id = str(uuid.uuid4())
    st.session_state.chat_messages = []
    st.session_state.last_turn = None
    st.session_state.shadow_turn = None
    st.session_state.last_prompt = None
    st.session_state.pending_prompt = initial_prompt
    st.session_state.home_prompt = ""
    st.session_state.active_page = "Conversation"


def _start_prompt_conversation() -> None:
    prompt = str(st.session_state.get("home_prompt", "")).strip()
    if prompt:
        _start_new_conversation(prompt)


def _continue_conversation() -> None:
    st.session_state.active_page = "Conversation"


def _render_employee_controls() -> tuple[str, str, str, bool]:
    st.markdown("#### Personalize answers")
    st.caption("Used for policy limits and city-tier rules.")
    grade = st.selectbox("Grade", ["L1", "L2", "L3", "L4"], key="employee_grade")
    home_city = st.selectbox("Home city", CITY_OPTIONS, key="employee_city")
    profile = st.selectbox(
        "Answer optimization",
        ["optimized", "baseline"],
        key="answer_profile",
        format_func=lambda value: (
            "Optimized" if value == "optimized" else "Baseline reference"
        ),
    )
    compare = st.toggle(
        "Compare with other profile",
        key="compare_profiles",
        help="Runs a read-only comparison; it does not change saved conversation context.",
    )
    return grade, home_city, profile, compare


def _render_profile_card(grade: str, home_city: str, profile: str) -> None:
    profile_label = "Optimized" if profile == "optimized" else "Baseline reference"
    st.markdown(
        f'<div class="rail-card"><div class="rail-card-title">Your employee profile</div>'
        f'<div class="profile-chip-row">'
        f'<span class="profile-chip">{html.escape(grade)}</span>'
        f'<span class="profile-chip">{html.escape(home_city)}</span>'
        f'<span class="profile-chip">{html.escape(profile_label)}</span></div>'
        f'<div class="rail-card-copy">Change these settings in the sidebar.</div></div>',
        unsafe_allow_html=True,
    )


def _render_page_notices(health: dict | None, api_state: str) -> None:
    if api_state == "Offline":
        _notice(
            "error",
            "API unavailable",
            "Start the local services, then retry your question.",
        )


def _read_output_json(filename: str) -> dict | None:
    path = OUT_DIR / filename
    if not path.exists():
        return None
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def _notice(kind: str, title: str, detail: str) -> None:
    kind = kind if kind in {"warning", "error", "info"} else "info"
    icon = {"warning": "!", "error": "×", "info": "i"}[kind]
    st.markdown(
        f'<div class="notice {kind}"><span class="notice-icon">{icon}</span>'
        f'<div><strong>{html.escape(title)}</strong>'
        f'<div class="notice-detail">{html.escape(detail)}</div></div></div>',
        unsafe_allow_html=True,
    )


def _is_placeholder(item: dict | None) -> bool:
    if not item:
        return False
    return bool(
        item.get("placeholder_pricing")
        or item.get("pricing_reportable") is False
        or item.get("test_only")
    )


def _display_cost(item: dict | None, *, inr_key="total_cost_inr", usd_key="total_cost_usd",
                  display_key="total_cost_display") -> str:
    if not item or _is_placeholder(item):
        return "TBD"
    display = item.get(display_key)
    if isinstance(display, str) and display.strip() and display != "TBD":
        return display
    inr, usd = item.get(inr_key), item.get(usd_key)
    if isinstance(inr, (int, float)) and isinstance(usd, (int, float)):
        return fmt_money(float(inr), float(usd))
    return "TBD"


def _five_turn_block_cost(messages: list[dict]) -> tuple[float | None, int]:
    """Sum known live turn costs in the current consecutive five-turn block."""
    turns = [
        message.get("turn")
        for message in messages
        if message.get("role") == "assistant" and isinstance(message.get("turn"), dict)
    ]
    if not turns:
        return None, 0
    block_start = ((len(turns) - 1) // 5) * 5
    block = turns[block_start:block_start + 5]
    values = [turn.get("total_cost_inr") for turn in block]
    if any(
        turn.get("placeholder_pricing")
        or not isinstance(value, (int, float))
        for turn, value in zip(block, values)
    ):
        return None, len(block)
    return sum(float(value) for value in values), len(block)


def _groq_token_cost(item: dict | None) -> tuple[float, float] | None:
    """Return the provider-token subtotal only when usage and INR pricing are verified."""
    if not item or item.get("test_only"):
        return None
    trace = item.get("trace") or {}
    route = trace.get("route") or item.get("route")
    if route in {"smalltalk", "tier0", "cache", "policy_rule"}:
        return 0.0, 0.0
    selection = trace.get("model_selection") or {}
    model_label = str(selection.get("model") or "").casefold()
    if selection.get("model_ref") is None and not selection.get("model"):
        return 0.0, 0.0
    if not model_label.startswith("groq/"):
        return None
    model_stages = {"rewrite", "generate", "verify", "context_compress"}
    all_model_rows = [
        row for row in (item.get("stage_costs") or [])
        if row.get("stage") in model_stages
        and (int(row.get("input_tokens") or 0) + int(row.get("output_tokens") or 0)) > 0
    ]
    if not all_model_rows or any(
        row.get("token_source") != "provider" for row in all_model_rows
    ):
        return None
    rows = all_model_rows
    if any(
        row.get("meta", {}).get("pricing_placeholder")
        or not isinstance(row.get("cost_usd"), (int, float))
        or not isinstance(row.get("cost_inr"), (int, float))
        or (float(row.get("cost_usd") or 0) > 0 and float(row.get("cost_inr") or 0) <= 0)
        for row in rows
    ):
        return None
    return (
        sum(float(row.get("cost_inr") or 0) for row in rows),
        sum(float(row.get("cost_usd") or 0) for row in rows),
    )


def _five_turn_groq_cost(messages: list[dict]) -> tuple[float, float, int] | None:
    """Sum Groq token charges for the latest five turns; local costs are excluded."""
    turns = [
        message.get("turn")
        for message in messages
        if message.get("role") == "assistant" and isinstance(message.get("turn"), dict)
    ]
    if not turns:
        return None
    start = ((len(turns) - 1) // 5) * 5
    block = turns[start:start + 5]
    values = [_groq_token_cost(turn) for turn in block]
    if any(value is None for value in values):
        return None
    return (
        sum(value[0] for value in values if value is not None),
        sum(value[1] for value in values if value is not None),
        len(block),
    )


def _live_usage_rows(usage: dict | None) -> list[dict[str, Any]]:
    """Format privacy-safe ledger aggregates for the Evidence live charts."""
    if not usage:
        return []
    rows = []
    for turn in usage.get("turns") or []:
        if int(turn.get("groq_model_calls") or 0) < 1:
            continue
        timestamp = str(turn.get("created_at") or "Recent")
        turn_label = f"{timestamp[:16].replace('T', ' ')} · #{turn.get('turn', '?')}"
        model_usage = turn.get("model_usage") or [{
            "model": usage.get("model") or "Groq model",
            "calls": turn.get("groq_model_calls", 0),
            "input_tokens": turn.get("input_tokens", 0),
            "output_tokens": turn.get("output_tokens", 0),
            "cost_inr": turn.get("groq_token_cost_inr"),
            "cost_usd": turn.get("groq_token_cost_usd"),
        }]
        for model_row in model_usage:
            cost_inr, cost_usd = model_row.get("cost_inr"), model_row.get("cost_usd")
            cost_display = (
                fmt_money(float(cost_inr), float(cost_usd))
                if isinstance(cost_inr, (int, float)) and isinstance(cost_usd, (int, float))
                else "TBD"
            )
            latency = turn.get("latency_ms")
            rows.append({
                "Turn": turn_label,
                "Model": str(model_row.get("model") or "Unknown model"),
                "Route": str(turn.get("route") or "—"),
                "Calls": int(model_row.get("calls") or 0),
                "Input tokens": int(model_row.get("input_tokens") or 0),
                "Output tokens": int(model_row.get("output_tokens") or 0),
                "Groq API cost (₹)": float(cost_inr) if isinstance(cost_inr, (int, float)) else None,
                "Groq API cost": cost_display,
                "Latency (ms)": float(latency) if isinstance(latency, (int, float)) else None,
            })
    return rows


def _render_live_usage_panel() -> None:
    """Render auto-refreshing provider usage from the persisted ledger."""
    st.markdown('<div class="home-section-title">Live Groq usage</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="home-section-copy">Charts refresh every 10 seconds from actual '
        'provider-reported ledger usage. They show Groq charges only; local and '
        'infrastructure costs are separate.</div>',
        unsafe_allow_html=True,
    )
    try:
        live_usage = _request("GET", "/ledger/usage")
    except Exception:
        live_usage = None
    live_rows = _live_usage_rows(live_usage)
    if not live_rows:
        st.info(
            "No Groq model calls are recorded yet. Greetings and exact policy-table answers "
            "may be handled locally; ask a policy question that needs model reasoning to populate these charts."
        )
        return

    models = sorted({row["Model"] for row in live_rows})
    cost_known = all(isinstance(row["Groq API cost (₹)"], (int, float)) for row in live_rows)
    total_cost_inr = sum(
        float(row["Groq API cost (₹)"] or 0.0) for row in live_rows
    )
    total_cost_usd = sum(
        float(model_row.get("cost_usd") or 0)
        for turn in (live_usage or {}).get("turns", [])
        for model_row in turn.get("model_usage", [])
        if isinstance(model_row.get("cost_usd"), (int, float))
    )
    model_calls = sum(row["Calls"] for row in live_rows)
    metric_columns = st.columns(4)
    metric_columns[0].metric("Model-backed turns", len({row["Turn"] for row in live_rows}))
    metric_columns[1].metric("Provider model calls", model_calls)
    metric_columns[2].metric(
        "Groq API charges · recent",
        fmt_money(total_cost_inr, total_cost_usd) if cost_known else "TBD",
    )
    metric_columns[3].metric("Models used", len(models))

    by_turn: dict[str, dict[str, Any]] = {}
    for row in live_rows:
        point = by_turn.setdefault(row["Turn"], {
            "Turn": row["Turn"],
            "Input tokens": 0,
            "Output tokens": 0,
            "Latency (ms)": row["Latency (ms)"],
            **{f"Cost · {model} (₹)": None for model in models},
        })
        point["Input tokens"] += row["Input tokens"]
        point["Output tokens"] += row["Output tokens"]
        cost = row["Groq API cost (₹)"]
        if cost is not None:
            existing = point[f"Cost · {row['Model']} (₹)"] or 0.0
            point[f"Cost · {row['Model']} (₹)"] = existing + cost
    chart_rows = list(by_turn.values())

    cost_columns = st.columns(3)
    with cost_columns[0]:
        st.markdown("#### Cost by turn and model")
        if any(isinstance(row["Groq API cost (₹)"], (int, float)) for row in live_rows):
            st.line_chart(
                chart_rows,
                x="Turn",
                y=[f"Cost · {model} (₹)" for model in models],
                height=250,
                width="stretch",
            )
        else:
            st.info("Token usage is present, but verified model rates or INR conversion are unavailable.")
    with cost_columns[1]:
        st.markdown("#### Provider tokens by turn")
        st.bar_chart(
            chart_rows,
            x="Turn",
            y=["Input tokens", "Output tokens"],
            height=250,
            width="stretch",
        )
    with cost_columns[2]:
        st.markdown("#### Response latency")
        st.line_chart(
            chart_rows,
            x="Turn",
            y="Latency (ms)",
            height=250,
            width="stretch",
        )

    st.markdown("#### Recent provider-call evidence")
    st.dataframe(live_rows, hide_index=True, width="stretch")
    st.caption(
        f"Model(s): {', '.join(models)} · up to the latest 100 ledger turns · "
        "model-token charges only, not full ParchiAi operating cost."
    )


def _live_cost_and_budget(item: dict) -> None:
    """Show reportable full spend, or an explicitly partial Groq token subtotal."""
    live_col, budget_col = st.columns(2)
    cost, turn_count = _five_turn_block_cost(
        st.session_state.get("chat_messages", [])
    )
    if _is_placeholder(item):
        model_cost = _groq_token_cost(item)
        groq_block = _five_turn_groq_cost(
            st.session_state.get("chat_messages", [])
        )
        with live_col:
            st.metric(
                "Groq API cost · this turn",
                fmt_money(model_cost[0], model_cost[1]) if model_cost is not None else "Unavailable",
            )
        with budget_col:
            st.metric(
                "Groq API cost · five turns",
                fmt_money(groq_block[0], groq_block[1]) if groq_block else "Unavailable",
            )
            st.caption(
                f"{groq_block[2]}/5 turns · Groq API charges only"
                if groq_block else
                "Provider token usage unavailable for this block"
            )
        st.caption(
            "Groq API charges only. Full ParchiAi cost also includes local retrieval, "
            "infrastructure, and ingestion, which remain TBD."
        )
        return
    with live_col:
        st.metric("Latest turn cost", _display_cost(item))
    with budget_col:
        budget_display = f"₹{_COST_BUDGET_INR:.2f}"
        if cost is None:
            st.metric("Current five-turn block", f"Cost TBD / {budget_display}")
            st.progress(
                0.0,
                text=f"{turn_count}/5 turns · measured cost unavailable",
            )
            st.caption("Fixed target · ₹0.20 per turn · judge/eval excluded.")
            return
        st.metric(
            "Current five-turn block",
            f"₹{cost:.2f} / {budget_display}",
        )
        st.progress(
            min(max(cost / _COST_BUDGET_INR, 0.0), 1.0),
            text=f"{turn_count}/5 turns · ₹{cost:.2f} of {budget_display}",
        )
        st.caption("Fixed target · ₹0.20 per turn · judge/eval excluded.")


def _display_mean_with_ci(item: dict | None) -> str:
    if not item:
        return "TBD"
    mean_inr = item.get("mean_cost_inr_per_conversation")
    mean_usd = item.get("mean_cost_usd_per_conversation")
    ci_inr = item.get("mean_cost_inr_ci95")
    ci_usd = item.get("mean_cost_usd_ci95")
    if not all(isinstance(value, (int, float)) for value in (mean_inr, mean_usd)):
        return "TBD"
    if not isinstance(ci_inr, dict) or not isinstance(ci_usd, dict):
        return "TBD"
    return (
        f"{fmt_money(mean_inr, mean_usd)} "
        f"(95% bootstrap CI {fmt_money(ci_inr['low'], ci_usd['low'])}–"
        f"{fmt_money(ci_inr['high'], ci_usd['high'])})"
    )


def _display_paired_saving(
    summary: dict | None, baseline_name: str = "baseline_mid"
) -> str:
    if not summary:
        return "TBD"
    inr = summary.get(
        f"paired_cost_saving_{baseline_name}_minus_optimized_inr"
    )
    usd = summary.get(
        f"paired_cost_saving_{baseline_name}_minus_optimized_usd"
    )
    if not isinstance(inr, dict) or not isinstance(usd, dict):
        return "TBD"
    ci_inr, ci_usd = inr.get("ci95"), usd.get("ci95")
    if not isinstance(ci_inr, dict) or not isinstance(ci_usd, dict):
        return "TBD"
    return (
        f"{fmt_money(inr['mean'], usd['mean'])} "
        f"(95% paired bootstrap CI {fmt_money(ci_inr['low'], ci_usd['low'])}–"
        f"{fmt_money(ci_inr['high'], ci_usd['high'])}; n={inr.get('n', 'TBD')})"
    )


def _display_accuracy_with_ci(value, interval) -> str:
    if not isinstance(value, (int, float)) or not isinstance(interval, dict):
        return "TBD"
    return f"{value:.1%} (95% Wilson CI {interval['low']:.1%}–{interval['high']:.1%})"


def _display_latency_with_ci(profile: dict | None, *, reportable: bool) -> str:
    if not profile or not reportable or not profile.get("latency_reportable"):
        return "TBD"
    mean = profile.get("mean_latency_ms_per_conversation")
    interval = profile.get("mean_latency_ms_ci95")
    if not isinstance(mean, (int, float)) or not isinstance(interval, dict):
        return "TBD"
    if not all(isinstance(interval.get(key), (int, float)) for key in ("low", "high")):
        return "TBD"
    return (
        f"{float(mean):,.0f} ms "
        f"(95% bootstrap CI {float(interval['low']):,.0f}–"
        f"{float(interval['high']):,.0f} ms)"
    )


def _cost_accuracy_rows(summary: dict | None) -> list[dict[str, str]]:
    profiles = (summary or {}).get("profiles") or {}
    cost_reportable = bool(summary and summary.get("pricing_reportable"))
    quality_reportable = bool(summary and summary.get("quality_reportable"))
    rows = []
    for label, profile_name in (
        ("Normal AI · baseline_mid", "baseline_mid"),
        ("CodeRed · optimized", "optimized"),
    ):
        profile = profiles.get(profile_name) or {}
        rows.append({
            "Metric": "AI cost per conversation",
            label: _display_mean_with_ci(profile) if cost_reportable else "TBD",
        })
        rows.append({
            "Metric": "Response time per conversation",
            label: _display_latency_with_ci(profile, reportable=quality_reportable),
        })
        rows.append({
            "Metric": "Accuracy",
            label: (
                _display_accuracy_with_ci(
                    profile.get("accuracy"), profile.get("accuracy_ci95")
                )
                if quality_reportable else "TBD"
            ),
        })
    # Transpose into a stable side-by-side table, retaining TBD for missing data.
    by_metric: dict[str, dict[str, str]] = {}
    for row in rows:
        metric = row.pop("Metric")
        by_metric.setdefault(metric, {"Metric": metric}).update(row)
    return list(by_metric.values())


def _stage_bar(stage_costs: list[dict], *, reportable: bool) -> str:
    if not reportable:
        return '<div class="stagebar-empty">Per-stage full cost unavailable until local and infrastructure rates are configured.</div>'
    priced = []
    for item in stage_costs:
        value = item.get("cost_inr")
        if isinstance(value, (int, float)) and value > 0:
            priced.append((
                str(item.get("stage", "")),
                float(value),
                str(item.get("cost_display") or fmt_money(float(value))),
            ))
    total = sum(value for _, value, _ in priced)
    if total <= 0:
        return '<div class="stagebar-empty">No priced stage data for this turn.</div>'
    colors = (
        "#157f78", "#2d9c91", "#5476a8", "#7e68a5", "#d18b42",
        "#bd645d", "#47778c", "#8a9d57", "#716e83", "#b17e8b",
    )
    segments = []
    for index, (stage, value, display) in enumerate(priced):
        title = html.escape(f"{stage}: {display}")
        width = value / total * 100
        segments.append(
            f'<span title="{title}" aria-label="{title}" '
            f'style="display:block;width:{width:.3f}%;background:{colors[index % len(colors)]}"></span>'
        )
    return '<div class="stagebar">' + "".join(segments) + "</div>"


def _citation_refs(item: dict) -> list[str]:
    values = item.get("citations") or []
    refs = []
    for value in values:
        if isinstance(value, dict):
            filename = value.get("file") or value.get("doc_id") or "policy"
            section = value.get("section") or value.get("section_number") or "?"
            reference = f"{filename} §{section}"
        else:
            reference = str(value).strip().strip("[]")
        if reference and reference not in refs:
            refs.append(reference)
    return refs


def _render_citations(item: dict) -> None:
    refs = _citation_refs(item)
    if not refs:
        if item.get("refused"):
            st.caption("Policy refusal · no unsupported rule was supplied")
        return
    chips = "".join(
        f'<span class="source-chip">[{html.escape(reference)}]</span>'
        for reference in refs
    )
    with st.expander(f"Sources · {len(refs)}", expanded=True):
        st.markdown(f'<div class="source-list">{chips}</div>', unsafe_allow_html=True)


def _render_trust_mode(item: dict) -> None:
    trace = item.get("trace") or {}
    trust = trace.get("trust_evidence") or {}
    status = str(trust.get("verification_status") or "unavailable")
    title = {
        "passed": "Verifier passed",
        "refused": "Refused / policy coverage not established",
        "failed": "Verifier failed",
        "not_applicable": "No policy claim in this turn",
        "unavailable": "Proof details unavailable",
    }.get(status, status.replace("_", " ").title())
    evidence = trust.get("evidence") or []
    with st.expander("Trust Mode · proof for this answer", expanded=True):
        if status == "passed":
            st.success(title)
        elif status in {"refused", "failed"}:
            st.warning(title)
        else:
            st.caption(title)
        reasons = trust.get("verification_reasons") or []
        if reasons:
            st.caption("Verification notes: " + ", ".join(map(str, reasons)))
        if not evidence:
            if status == "refused":
                st.info(
                    "No factual answer was supplied. The response lists the closest "
                    "policy sections when available."
                )
            elif status == "not_applicable":
                st.caption("This turn only saved context or requested clarification.")
            else:
                st.warning(
                    "No exact supporting sentence was linked to this saved answer. "
                    "Ask again to retrieve current policy evidence."
                )
        for row in evidence:
            document = str(row.get("document") or "policy document")
            section = str(row.get("section") or "section unavailable")
            page = row.get("page")
            locator = f"{document} §{section}"
            if page is not None:
                locator += f" · page {page}"
            else:
                locator += " · page number not supplied; section locator used"
            st.markdown(f"**{html.escape(locator)}**")
            match_status = str(row.get("match_status") or "unmatched")
            if row.get("supporting_sentence"):
                st.code(str(row["supporting_sentence"]), language=None)
                if match_status == "exact_value_match":
                    caption = "Verbatim policy sentence · cited value matched"
                elif match_status.startswith("text_overlap"):
                    caption = "Verbatim policy sentence · lexical locator; review the full context"
                else:
                    caption = "Verbatim candidate sentence · support match not established"
                st.caption(caption)
            else:
                st.warning(
                    f"No exact supporting sentence was matched ({match_status}). "
                    "The verifier status above is shown separately."
                )


def _render_model_selection(item: dict) -> None:
    selection = ((item.get("trace") or {}).get("model_selection") or {})
    model = selection.get("model")
    reason = selection.get("reason")
    if model:
        st.caption(f"Model selected: **{html.escape(str(model))}** · {html.escape(str(reason or 'reason unavailable'))}")
    else:
        st.caption(f"Model selection: {html.escape(str(reason or 'not recorded'))}")


def _turn_badges(item: dict, *, shadow: bool = False) -> None:
    badges = []
    trace = item.get("trace") or {}
    smalltalk = trace.get("route") == "smalltalk"
    if trace.get("pii_masked"):
        badges.append(("success", "PII masked"))
    if shadow or item.get("shadow"):
        badges.append(("shadow", "SHADOW · excluded from totals"))
    if item.get("cache_hit"):
        badges.append(("success", "Cache hit"))
    if item.get("escalated"):
        badges.append(("warning", "Escalated"))
    if item.get("replayed"):
        badges.append(("neutral", "REPLAY"))
    if item.get("refused"):
        badges.append(("warning", "Policy refusal"))
    if item.get("placeholder_pricing") and not smalltalk:
        badges.append(("warning", "Full cost TBD"))
    if badges:
        labels = "".join(
            f'<span class="status-pill {kind}">{html.escape(label)}</span>'
            for kind, label in badges
        )
        st.markdown(f'<div class="badge-row">{labels}</div>', unsafe_allow_html=True)


def _apply_styles():
    st.markdown(
        """
        <style>
        :root {
          --ink: #302b25;
          --muted: #756d61;
          --teal: #176f68;
          --teal-soft: #e6f0e8;
          --line: #dfd5c3;
          --canvas: #f2ecdf;
          --paper: #fffdf7;
          --raised: 7px 7px 16px #dcd3c3, -7px -7px 16px #fffdf9;
          --raised-soft: 4px 4px 10px #ded6c8, -4px -4px 10px #fffdf8;
          --pressed: inset 3px 3px 7px #ded5c5, inset -3px -3px 7px #fffdf8;
        }
        .stApp {
          --text-color: #302b25;
          --background-color: #f2ecdf;
          --secondary-background-color: #eee6d8;
          --primary-color: #176f68;
          color: var(--ink);
        }
        html, body, [class*="css"] {
          font-family: Inter, ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif;
          color: var(--ink);
        }
        [data-testid="stMarkdownContainer"] p,
        [data-testid="stMarkdownContainer"] li,
        [data-testid="stMarkdownContainer"] h1,
        [data-testid="stMarkdownContainer"] h2,
        [data-testid="stMarkdownContainer"] h3,
        [data-testid="stMarkdownContainer"] h4,
        [data-testid="stChatMessage"] p,
        [data-testid="stCaptionContainer"] p {
          color:#302b25 !important;
        }
        [data-testid="stCaptionContainer"] p { color:#756d61 !important; }
        [data-testid="stAppViewContainer"] { background: var(--canvas); }
        [data-testid="stHeader"] { background: rgba(242,236,223,.94); }
        [data-testid="stMainBlockContainer"] {
          max-width: 1500px;
          padding-top: 1.25rem;
          padding-bottom: 2.5rem;
          padding-left: clamp(1.25rem, 3vw, 3rem);
          padding-right: clamp(1.25rem, 3vw, 3rem);
        }
        [data-testid="stSidebar"] {
          min-width: 238px !important;
          max-width: 238px !important;
          background: #eee6d8;
          border-right: 1px solid var(--line);
          box-shadow:inset -4px 0 12px rgba(101,83,58,.055);
        }
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h1,
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h2,
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h3,
        [data-testid="stSidebar"] [data-testid="stWidgetLabel"] p,
        [data-testid="stSidebar"] [data-testid="stCheckbox"] label,
        [data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {
          color: #302b25 !important;
        }
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h3 {
          color: var(--ink);
          letter-spacing: -.02em;
        }
        [data-testid="stSidebar"] [data-baseweb="select"] > div {
          background:#fffdf7 !important;
          color:#302b25 !important;
          border:1px solid #ded3c0 !important;
          border-radius:13px !important;
        }
        [data-testid="stSidebar"] [data-baseweb="select"] input {
          color:#302b25 !important;
        }
        [data-testid="stSidebar"] [data-testid="stButton"] button {
          color:#423b31 !important;
          background:#fffdf7 !important;
          border:1px solid #ded3c0 !important;
        }
        .st-key-employee-panel [data-baseweb="select"] > div {
          background:#fffdf7 !important;
          color:#302b25 !important;
          border:1px solid #d9cfbe !important;
          border-radius:14px !important;
          box-shadow:var(--pressed);
        }
        .st-key-employee-panel [data-testid="stCaptionContainer"] p {
          color:#62594c !important;
        }
        .st-key-employee-panel [data-baseweb="select"] input,
        .st-key-employee-panel [data-baseweb="select"] div,
        .st-key-employee-panel [data-baseweb="select"] svg {
          color:#302b25 !important;
          -webkit-text-fill-color:#302b25 !important;
        }
        .hero {
          display:flex; align-items:center; justify-content:space-between; gap:1rem;
          background:linear-gradient(110deg,#fffdf7 58%,#efe3cf);
          border:1px solid var(--line); border-radius:24px;
          padding:1.15rem 1.35rem; margin:.25rem 0 1.1rem 0;
          box-shadow:var(--raised);
        }
        .hero-brand { display:flex; align-items:center; gap:.9rem; min-width:0; }
        .brand-mark {
          width:44px; height:44px; border-radius:13px; display:grid; place-items:center;
          color:#fffdf7; background:var(--teal); font-weight:800; font-size:1.05rem;
          box-shadow:0 5px 12px rgba(23,111,104,.2);
        }
        .hero-title { color:var(--ink); font-size:1.2rem; font-weight:750; line-height:1.25; }
        .hero-subtitle { color:var(--muted); font-size:.84rem; margin-top:.18rem; }
        .hero-meta { display:flex; align-items:center; justify-content:flex-end; gap:.5rem; flex-wrap:wrap; }
        .st-key-employee-panel {
          background:#f5efe3;
          border:1px solid #ded4c2;
          border-radius:24px;
          padding:1.3rem 1.4rem .95rem;
          margin:.2rem 0 1rem;
          box-shadow:var(--raised);
        }
        .profile-eyebrow {
          color:#176f68; font-size:.72rem; font-weight:800; letter-spacing:.12em;
          margin-bottom:.35rem;
        }
        .profile-title {
          color:var(--ink); font-size:1.2rem; line-height:1.3;
          font-weight:760; letter-spacing:-.02em;
        }
        .profile-copy {
          color:var(--muted); font-size:.88rem; line-height:1.45;
          margin:.28rem 0 .8rem;
        }
        [data-testid="stRadio"] > div[role="radiogroup"] {
          display:flex; gap:.35rem; padding:.35rem;
          background:#eee6d8; border:1px solid #e0d6c5; border-radius:16px;
          box-shadow:var(--pressed);
        }
        [data-testid="stRadio"] label {
          border-radius:12px; padding:.48rem .9rem;
          color:#62594c !important; font-weight:650;
        }
        [data-testid="stRadio"] label[data-baseweb="radio"] > div:first-child {
          display:none !important;
        }
        [data-testid="stRadio"] label:has(input:checked) {
          background:#fffdf7; color:#176f68 !important;
          box-shadow:var(--raised-soft);
        }
        .landing-hero {
          position:relative; overflow:hidden;
          background:linear-gradient(120deg,#fffdf7 0%,#f1e6d2 100%);
          border:1px solid #ded4c2; border-radius:24px;
          padding:clamp(1.5rem,4vw,3rem); margin:.5rem 0 1rem;
          box-shadow:var(--raised);
        }
        .landing-eyebrow {
          color:#176f68; font-size:.72rem; font-weight:800;
          letter-spacing:.13em; margin-bottom:.65rem;
        }
        .landing-title {
          color:#302b25; font-size:clamp(1.8rem,3.4vw,2.7rem);
          font-weight:780; letter-spacing:-.04em; line-height:1.12;
          max-width:18ch;
        }
        .landing-copy {
          color:#6c6255; font-size:1rem; line-height:1.6;
          max-width:64ch; margin-top:.8rem;
        }
        .home-section-title {
          color:#302b25; font-size:1.18rem; font-weight:750;
          letter-spacing:-.02em; margin:1.6rem 0 .25rem;
        }
        .home-section-copy {
          color:#756d61; font-size:.88rem; line-height:1.5;
          margin-bottom:.8rem;
        }
        .home-feature {
          min-height:175px; padding:1.1rem 1.2rem;
          border:1px solid #ded4c2; border-radius:18px;
          background:#f7f1e6; box-shadow:var(--raised-soft);
        }
        .home-feature-icon {
          display:grid; place-items:center; width:36px; height:36px;
          margin-bottom:.65rem; border-radius:12px;
          background:#e4efe5; color:#176f68; font-weight:800;
          box-shadow:var(--pressed);
        }
        .home-feature-title {
          color:#302b25; font-weight:750; font-size:.96rem;
          margin-bottom:.3rem;
        }
        .home-feature-copy {
          color:#6c6255; font-size:.84rem; line-height:1.5;
        }
        .home-difference {
          border:1px solid #ded4c2; border-radius:18px;
          background:#f7f1e6; padding:1rem 1.2rem;
          box-shadow:var(--raised-soft); margin:.55rem 0;
        }
        .home-difference strong { color:#176f68; }
        .provider-note {
          border:1px solid #d9cfbe; border-radius:15px;
          background:#eee6d8; padding:.8rem 1rem; margin-top:1rem;
          color:#61594e; font-size:.84rem; line-height:1.5;
          box-shadow:var(--pressed);
        }
        .status-pill {
          display:inline-flex; align-items:center; border-radius:999px; padding:.32rem .68rem;
          font-size:.76rem; font-weight:650; border:1px solid var(--line); background:#faf6ed;
          color:#425466; white-space:nowrap;
        }
        .status-pill.success { background:#e8f3e8; color:#315e3f; border-color:#d2e2cf; }
        .status-pill.warning { background:#fff3d9; color:#815c12; border-color:#ead8ae; }
        .status-pill.shadow { background:#f1ebdf; color:#685a45; border-color:#e2d5bf; }
        .status-pill.neutral { background:#f2ecdf; color:#61594e; border-color:#e4d8c4; }
        .badge-row { display:flex; flex-wrap:wrap; gap:.4rem; margin:.45rem 0 .65rem; }
        .source-list { display:flex; flex-wrap:wrap; gap:.4rem; }
        .source-chip {
          display:inline-block; color:#17645e; background:var(--teal-soft);
          border:1px solid #cbded1; border-radius:999px; padding:.35rem .65rem;
          font-size:.82rem; font-weight:600;
        }
        .stagebar {
          display:flex; width:100%; height:12px; border-radius:999px;
          overflow:hidden; background:#e8dfcf; margin:.55rem 0 .2rem;
        }
        .stagebar-empty {
          color:var(--muted); background:#fbf8f0; border:1px dashed #d7cbb6;
          border-radius:10px; padding:.55rem .7rem; font-size:.82rem;
        }
        .section-heading { color:var(--ink); font-size:1.02rem; font-weight:700; margin:.15rem 0 .7rem; }
        .welcome-card {
          position:relative; overflow:hidden;
          border:1px solid var(--line); border-radius:20px; background:#f7f0e3;
          padding:1.15rem 1.25rem; margin:.3rem 0 1rem;
          box-shadow:var(--raised);
        }
        .welcome-title { position:relative; z-index:1; font-weight:720; color:var(--ink); font-size:1.02rem; margin-bottom:.25rem; }
        .welcome-copy { position:relative; z-index:1; color:var(--muted); font-size:.9rem; line-height:1.5; }
        .suggestion-row { display:flex; flex-wrap:wrap; gap:.45rem; margin-top:.8rem; }
        .suggestion-chip {
          border:1px solid #d8cbb6; background:#faf4e8; color:#4d6756;
          border-radius:999px; padding:.3rem .62rem; font-size:.78rem;
        }
        .welcome-art {
          position:absolute; right:1.1rem; top:.8rem; width:54px; height:62px;
          border:1px solid #d9cfba; border-radius:14px; background:#fbf6ea;
          transform:rotate(7deg); opacity:.8; box-shadow:0 5px 12px rgba(83,67,43,.08);
        }
        .welcome-art:before {
          content:"₹"; position:absolute; top:7px; left:9px; width:25px; height:25px;
          display:grid; place-items:center; border-radius:8px; background:#dff2ef;
          color:#176f68; font-size:1rem; font-weight:800;
        }
        .welcome-art:after {
          content:""; position:absolute; left:10px; right:9px; bottom:11px; height:13px;
          border-top:2px solid #c9d8c8; border-bottom:2px solid #c9d8c8;
        }
        .insight-icon {
          display:grid; place-items:center; width:34px; height:34px; margin-bottom:.55rem;
          border-radius:11px; background:#e6f0e8; color:#176f68; font-weight:800;
        }
        .comparison-label {
          color:#5d5448; font-size:.72rem; font-weight:750; letter-spacing:.08em;
          padding-bottom:.3rem; border-bottom:1px solid var(--line); margin-bottom:.5rem;
        }
        .shadow-label { color:#75604c; }
        .sidebar-note {
          color:var(--muted); font-size:.78rem; line-height:1.45;
          border-top:1px solid var(--line); padding-top:.7rem; margin-top:.7rem;
        }
        .notice {
          display:flex; align-items:flex-start; gap:.7rem; border-radius:12px;
          padding:.7rem .9rem; margin:.45rem 0; border:1px solid var(--line);
          background:#fffdf7; color:#423b31; font-size:.88rem;
        }
        .notice.warning { background:#fff8e8; border-color:#ead9b1; color:#684b0d; }
        .notice.error { background:#fff0ed; border-color:#eac7bd; color:#7e2e28; }
        .notice.info { background:#edf4ec; border-color:#d4e0d1; color:#354f3d; }
        [data-testid="stAlertContainer"]:has([data-testid="stAlertContentInfo"]) {
          background:#edf4ec !important; border-color:#d4e0d1 !important;
        }
        [data-testid="stAlertContainer"]:has([data-testid="stAlertContentWarning"]) {
          background:#fff8e8 !important; border-color:#ead9b1 !important;
        }
        [data-testid="stAlertContainer"]:has([data-testid="stAlertContentError"]) {
          background:#fff0ed !important; border-color:#eac7bd !important;
        }
        .notice-icon {
          display:grid; place-items:center; flex:0 0 1.35rem; height:1.35rem;
          border-radius:50%; font-weight:800; background:rgba(83,67,43,.10);
        }
        .notice-detail { margin-top:.12rem; font-size:.82rem; opacity:.9; line-height:1.4; }
        .insight-empty {
          border:1px dashed #d4c8b4; border-radius:17px; padding:1rem;
          background:#fbf7ee; color:#665d50; font-size:.86rem; line-height:1.5;
        }
        div[data-testid="stChatMessage"] {
          border:1px solid var(--line); border-radius:18px; padding:.7rem .9rem;
          background:var(--paper); box-shadow:var(--raised-soft);
        }
        div[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {
          background:#edf4e9;
        }
        div[data-testid="stMetric"] {
          background:var(--paper); border:1px solid var(--line); border-radius:16px;
          padding:.72rem .85rem; box-shadow:var(--raised-soft);
        }
        div[data-testid="stMetricLabel"],
        [data-testid="stMetricLabel"],
        [data-testid="stMetricLabel"] *,
        [data-testid="stMetricLabel"] p { color:#756d61 !important; }
        div[data-testid="stMetricValue"],
        div[data-testid="stMetricValue"] p,
        div[data-testid="stMetricValue"] span {
          color:#302b25 !important;
        }
        [data-testid="stAlert"] p,
        [data-testid="stAlert"] [data-testid="stMarkdownContainer"] {
          color:#423b31 !important;
        }
        [data-testid="stChatInput"] [data-baseweb="textarea"] {
          background:#fffdf7 !important;
          border:1px solid #ded3c0 !important;
          border-radius:16px !important;
        }
        [data-testid="stChatInput"] > div,
        [data-testid="stChatInput"] [data-baseweb="base-input"] {
          background:#fffdf7 !important;
        }
        [data-testid="stChatInput"] [data-testid="stChatInputTextArea"] {
          background:#fffdf7 !important;
          color:#302b25 !important;
          caret-color:#176f68 !important;
          -webkit-text-fill-color:#302b25 !important;
          border:0 !important;
        }
        [data-testid="stChatInput"] [data-testid="stChatInputTextArea"]::placeholder {
          color:#756d61 !important;
          opacity:1 !important;
        }
        [data-testid="stChatInput"] [data-testid="stChatInputSubmitButton"] {
          color:#fffdf7 !important;
          background:#176f68 !important;
        }
        div[data-testid="stTabs"] button { font-weight:650; }
        div[data-testid="stTabs"] button p { color:#655d52 !important; }
        div[data-testid="stTabs"] button[aria-selected="true"] {
          color:var(--teal); border-bottom-color:var(--teal);
        }
        div[data-testid="stTabs"] button[aria-selected="true"] p { color:var(--teal) !important; }
        div[data-testid="stExpander"] {
          border:1px solid var(--line); border-radius:15px; background:var(--paper);
          box-shadow:var(--raised-soft);
        }
        div[data-testid="stExpander"] summary,
        div[data-testid="stExpander"] summary span,
        div[data-testid="stExpander"] summary p {
          color:#423b31 !important;
          background:#f7f0e3 !important;
        }
        div[data-testid="stButton"] button {
          border-radius:999px; border-color:#d8cbb6; color:#423b31;
          background:#faf5ea; font-weight:650; min-height:2.55rem;
          box-shadow:var(--raised-soft);
          transition:box-shadow .16s ease, transform .16s ease, background .16s ease;
        }
        div[data-testid="stButton"] button:hover {
          border-color:#9bbdb2; color:#145e58;
          box-shadow:2px 2px 5px #ded5c5, -2px -2px 5px #fffdf8;
          transform:translateY(-1px);
        }
        div[data-testid="stButton"] button:active {
          box-shadow:var(--pressed);
          transform:translateY(0);
        }
        div[data-testid="stButton"] button[kind="primary"] {
          background:var(--teal); border-color:var(--teal); color:#fffdf7;
          box-shadow:4px 4px 9px rgba(23,111,104,.22), -3px -3px 7px #fffdf8;
        }
        div[data-testid="stButton"] button[kind="primary"] p,
        div[data-testid="stButton"] button[kind="primary"] span,
        div[data-testid="stButton"] button[kind="primary"] div {
          color:#fffdf7 !important;
          -webkit-text-fill-color:#fffdf7 !important;
        }
        div[data-testid="stButton"] button[kind="primary"]:hover,
        div[data-testid="stButton"] button[kind="primary"]:hover * {
          background:#176f68 !important;
          border-color:#176f68 !important;
          color:#fffdf7 !important;
          -webkit-text-fill-color:#fffdf7 !important;
        }
        /* Clean policy workspace: cool neutrals, crisp navy, and coral accents. */
        :root {
          --ink:#18345b;
          --muted:#6b7890;
          --teal:#246fd0;
          --teal-soft:#e9f2ff;
          --line:#e3e8f0;
          --canvas:#f5f7fb;
          --paper:#ffffff;
          --raised:0 10px 28px rgba(24,52,91,.08);
          --raised-soft:0 5px 16px rgba(24,52,91,.07);
          --pressed:inset 0 1px 3px rgba(24,52,91,.08);
        }
        .stApp {
          --text-color:#18345b;
          --background-color:#f5f7fb;
          --secondary-background-color:#f0f2f6;
          --primary-color:#fa617e;
          color:#18345b;
        }
        [data-testid="stAppViewContainer"] { background:#f5f7fb; }
        [data-testid="stHeader"] { background:rgba(245,247,251,.95); }
        [data-testid="stMainBlockContainer"] {
          max-width:1550px;
          padding-top:4rem;
          padding-bottom:2.5rem;
          padding-left:clamp(1rem,2.4vw,2.25rem);
          padding-right:clamp(1rem,2.4vw,2.25rem);
        }
        [data-testid="stSidebar"] {
          min-width:0 !important;
          max-width:260px !important;
          width:auto !important;
          flex:0 0 auto !important;
          background:#f0f2f6;
          border-right:1px solid #e3e8f0;
          box-shadow:none;
        }
        .sidebar-brand {
          display:flex; align-items:center; gap:.65rem;
          color:#18345b; font-size:1.35rem; font-weight:800;
          letter-spacing:-.03em; padding:.25rem 0 .7rem;
        }
        .sidebar-brand-mark {
          display:grid; place-items:center; width:34px; height:34px;
          border-radius:11px; background:linear-gradient(135deg,#ff6380,#ff9b55);
          color:white; font-size:1rem; font-weight:850;
          box-shadow:0 4px 12px rgba(248,96,124,.26);
        }
        [data-testid="stSidebar"] [data-testid="stRadio"] > div[role="radiogroup"] {
          display:flex; flex-direction:column; gap:.22rem;
          background:transparent; border:0; padding:.2rem 0;
          box-shadow:none;
        }
        [data-testid="stSidebar"] [data-testid="stRadio"] label[data-baseweb="radio"] {
          display:flex; align-items:center; width:100%;
          min-height:2.45rem; padding:.4rem .7rem;
          border-radius:11px; color:#53647e !important;
          font-weight:620; transition:background .15s ease, color .15s ease;
        }
        [data-testid="stSidebar"] [data-testid="stRadio"] label[data-baseweb="radio"] > div:first-child {
          display:none !important;
        }
        [data-testid="stSidebar"] [data-testid="stRadio"] label[data-baseweb="radio"]:has(input:checked) {
          background:#ffffff; color:#1b4f91 !important;
          box-shadow:0 2px 8px rgba(30,57,92,.08);
        }
        [data-testid="stSidebar"] [data-testid="stRadio"] label[data-baseweb="radio"] p {
          color:#53647e !important;
          -webkit-text-fill-color:#53647e !important;
        }
        [data-testid="stSidebar"] [data-testid="stRadio"] label[data-baseweb="radio"]:has(input:checked) p {
          color:#1b4f91 !important;
          -webkit-text-fill-color:#1b4f91 !important;
        }
        .hero {
          display:flex; align-items:center; justify-content:space-between; gap:1rem;
          background:transparent; border:0; border-radius:0;
          padding:.15rem 0 .8rem; margin:0 0 .3rem;
          box-shadow:none;
        }
        .page-title {
          color:#18345b; font-size:1.22rem; font-weight:760;
          letter-spacing:-.02em;
        }
        .hero-meta { gap:.4rem; }
        .status-pill {
          border:1px solid #e3e8f0; border-radius:999px;
          background:white; color:#51627b; font-size:.72rem;
          padding:.3rem .6rem; box-shadow:none;
        }
        .status-pill.success { background:#eaf7f2; border-color:#cfece0; color:#168463; }
        .status-pill.warning { background:#fff5e9; border-color:#f3dfc3; color:#936320; }
        .status-pill.neutral { background:#f8faff; border-color:#e5eaf1; color:#55657d; }
        .status-pill.shadow { background:#f4f0ff; border-color:#e5ddff; color:#63519b; }
        .st-key-home-chat-card {
          background:linear-gradient(#ffffff,#ffffff) padding-box,
                     linear-gradient(120deg,#ff718e,#ffc078) border-box;
          border:1px solid transparent; border-radius:20px;
          padding:1.1rem 1.2rem 1.25rem;
          box-shadow:0 12px 30px rgba(24,52,91,.09);
        }
        .assistant-heading { display:flex; align-items:center; gap:.7rem; margin-bottom:.8rem; }
        .assistant-mark {
          display:grid; place-items:center; flex:0 0 38px; height:38px;
          border-radius:13px; background:linear-gradient(135deg,#ff6380,#ff9457);
          color:white; font-size:1.1rem; box-shadow:0 5px 12px rgba(248,96,124,.2);
        }
        .assistant-title { color:#18345b; font-size:1rem; font-weight:760; }
        .assistant-subtitle { color:#79869a; font-size:.76rem; margin-top:.12rem; }
        .assistant-welcome {
          color:#f16680; font-size:1.12rem; font-weight:720;
          text-align:center; margin:.85rem 0 .3rem;
        }
        .assistant-copy {
          color:#718098; font-size:.84rem; text-align:center;
          line-height:1.5; margin:0 auto 1rem; max-width:48ch;
        }
        .suggestion-heading {
          color:#68778d; font-size:.75rem; font-weight:700;
          margin:1rem 0 .35rem;
        }
        .rail-card {
          background:#fff; border:1px solid #e7ebf2;
          border-radius:16px; padding:1rem 1.05rem;
          margin:0 0 .8rem; box-shadow:0 5px 16px rgba(24,52,91,.06);
        }
        .rail-card-title {
          color:#18345b; font-size:.94rem; font-weight:750;
          margin-bottom:.65rem;
        }
        .rail-card-copy { color:#77849a; font-size:.76rem; margin-top:.55rem; }
        .profile-chip-row { display:flex; gap:.35rem; flex-wrap:wrap; }
        .profile-chip {
          display:inline-flex; align-items:center; padding:.35rem .55rem;
          border-radius:999px; background:#eef5ff; color:#245eab;
          border:1px solid #dce9fa; font-size:.76rem; font-weight:680;
        }
        .rail-list-item {
          display:flex; align-items:flex-start; gap:.6rem;
          padding:.55rem 0; border-top:1px solid #eef1f5;
        }
        .rail-list-item > span {
          display:grid; place-items:center; width:24px; height:24px; flex:0 0 24px;
          border-radius:8px; background:#fff0f2; color:#f06480;
          font-size:.68rem; font-weight:800;
        }
        .rail-list-item strong { display:block; color:#25446f; font-size:.78rem; }
        .rail-list-item small { display:block; color:#78869b; font-size:.72rem; line-height:1.4; margin-top:.12rem; }
        .st-key-home-chat-card [data-testid="stTextInputRootElement"] {
          background:#fff !important; border:1px solid #dce2eb !important;
          border-radius:13px !important; min-height:3rem;
          box-shadow:inset 0 1px 2px rgba(24,52,91,.04) !important;
        }
        .st-key-home-chat-card [data-testid="stTextInputRootElement"] [data-baseweb="base-input"] {
          background:#fff !important;
        }
        .st-key-home-chat-card [data-testid="stTextInputRootElement"]:has(input:focus) {
          border-color:#f27b91 !important;
          box-shadow:0 0 0 3px rgba(242,123,145,.14) !important;
        }
        .st-key-home-chat-card [data-testid="stTextInputRootElement"] input {
          background:transparent !important; border:0 !important;
          border-radius:13px !important; min-height:3rem;
          color:#18345b !important; outline:none !important;
          box-shadow:none !important;
        }
        .st-key-home-chat-card [data-testid="stTextInput"] input::placeholder {
          color:#7b879a !important; opacity:1 !important;
          -webkit-text-fill-color:#7b879a !important;
        }
        div[data-testid="stButton"] button {
          border:1px solid #e0e5ed; border-radius:11px;
          background:#fff; color:#334d70; min-height:2.45rem;
          box-shadow:none; font-size:.82rem; font-weight:620;
          transition:background .14s ease,border-color .14s ease,color .14s ease;
        }
        div[data-testid="stButton"] button:hover {
          background:#fff7f8; border-color:#f5a0ad; color:#b94e68;
          box-shadow:0 3px 10px rgba(24,52,91,.06); transform:none;
        }
        div[data-testid="stButton"] button[kind="primary"],
        div[data-testid="stButton"] button[kind="primary"]:hover {
          background:linear-gradient(100deg,#f65e84,#ff744f) !important;
          border-color:#f65e84 !important; color:#fff !important;
          box-shadow:0 5px 12px rgba(246,94,132,.22);
        }
        div[data-testid="stButton"] button[kind="primary"] *,
        div[data-testid="stButton"] button[kind="primary"]:hover * {
          color:#fff !important; -webkit-text-fill-color:#fff !important;
        }
        div[data-testid="stFormSubmitButton"] button[kind="primaryFormSubmit"] {
          background:linear-gradient(100deg,#f65e84,#ff744f) !important;
          border:1px solid #f65e84 !important; color:#fff !important;
          border-radius:11px !important; box-shadow:0 5px 12px rgba(246,94,132,.22);
        }
        div[data-testid="stFormSubmitButton"] button[kind="primaryFormSubmit"] p,
        div[data-testid="stFormSubmitButton"] button[kind="primaryFormSubmit"] span {
          color:#fff !important; -webkit-text-fill-color:#fff !important;
        }
        div[data-testid="stChatMessage"] {
          background:#fff; border:1px solid #e5eaf1; border-radius:15px;
          box-shadow:0 4px 13px rgba(24,52,91,.055); padding:.75rem .9rem;
        }
        div[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {
          background:#eef5ff; border-color:#dfeafa;
        }
        [data-testid="stChatInput"] [data-baseweb="textarea"] {
          background:white !important; border:1px solid #dce2eb !important;
          border-radius:14px !important; box-shadow:0 3px 12px rgba(24,52,91,.05);
        }
        [data-testid="stChatInput"] [data-testid="stChatInputTextArea"] {
          background:white !important; color:#18345b !important;
          caret-color:#f16680 !important; -webkit-text-fill-color:#18345b !important;
        }
        .notice {
          border-radius:11px; padding:.48rem .7rem; margin:.2rem 0 .55rem;
          border:1px solid #f2dfc5; background:#fff8ee;
          color:#74572b; font-size:.78rem;
        }
        .notice-detail { font-size:.74rem; margin-top:.06rem; }
        .sidebar-pricing {
          margin-top:1rem; padding:.6rem .7rem;
          border:1px solid #f0dfc7; border-radius:10px;
          background:#fff8ee; color:#82612d;
          font-size:.66rem; font-weight:800; line-height:1.5;
        }
        .sidebar-pricing span { font-weight:500; color:#857b6f; }
        .provider-note {
          margin-top:.7rem; border:1px solid #e3e9f1;
          border-radius:12px; background:#f8faff;
          color:#718098; font-size:.75rem; line-height:1.45;
          padding:.65rem .75rem; box-shadow:none;
        }
        .provider-note strong { color:#315785; }
        div[data-testid="stMetric"] {
          background:#fff; border:1px solid #e6ebf2;
          border-radius:14px; box-shadow:0 4px 12px rgba(24,52,91,.05);
        }
        div[data-testid="stExpander"] {
          background:#fff; border:1px solid #e4e9f0; border-radius:12px;
          box-shadow:none;
        }
        div[data-testid="stExpander"] summary,
        div[data-testid="stExpander"] summary span,
        div[data-testid="stExpander"] summary p {
          background:#fff !important; color:#29476f !important;
        }
        .stagebar-empty,.insight-empty {
          background:#f7f9fc; border-color:#e1e7ef; border-radius:12px;
          color:#728198;
        }
        @media (max-width: 900px) {
          div[data-testid="stHorizontalBlock"]:has(.chat-layout-anchor) {
            flex-wrap:wrap !important;
          }
          div[data-testid="stHorizontalBlock"]:has(.chat-layout-anchor)
          > div[data-testid="stColumn"] {
            flex:1 1 100% !important;
            width:100% !important;
            max-width:100% !important;
          }
        }
        @media (max-width: 900px) {
          .hero { align-items:flex-start; flex-direction:column; }
          .hero-meta { justify-content:flex-start; }
          [data-testid="stMainBlockContainer"] { padding-left:1rem; padding-right:1rem; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _hero(
    api_state: str,
    profile: str,
    grade: str,
    city: str,
    policy_version: str,
    provider_state: str,
    page: str,
):
    status_class = "success" if api_state == "Online" else "warning"
    status_label = "API online" if api_state == "Online" else "API offline"
    provider_class = "success" if "configured" in provider_state.casefold() else "neutral"
    st.markdown(
        f"""
        <div class="hero">
          <div class="page-title">{html.escape(page)}</div>
          <div class="hero-meta">
            <span class="status-pill {status_class}">{status_label}</span>
            <span class="status-pill {provider_class}">{html.escape(provider_state)}</span>
            <span class="status-pill neutral">Policy {html.escape(policy_version)}</span>
            <span class="status-pill neutral">{html.escape(grade)} · {html.escape(city)}</span>
            <span class="status-pill neutral">{html.escape(profile.title())} profile</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _show_turn(item: dict, *, shadow: bool = False) -> None:
    answer = str(item.get("answer") or "No answer returned.")
    trace = item.get("trace") or {}
    smalltalk = trace.get("route") == "smalltalk"
    st.markdown(answer)
    badges = []
    if shadow or item.get("shadow"):
        badges.append(("shadow", "SHADOW · excluded from totals"))
    if item.get("cache_hit"):
        badges.append(("success", "Cache hit"))
    if item.get("escalated"):
        badges.append(("warning", "Escalated"))
    if item.get("replayed"):
        badges.append(("neutral", "REPLAY"))
    if item.get("refused"):
        badges.append(("warning", "Policy refusal"))
    if item.get("placeholder_pricing") and not smalltalk:
        badges.append(("warning", "Full cost TBD"))
    if badges:
        badge_html = "".join(
            f'<span class="status-pill {kind}">{html.escape(label)}</span>'
            for kind, label in badges
        )
        st.markdown(f'<div class="badge-row">{badge_html}</div>', unsafe_allow_html=True)

    refs = []
    for value in item.get("citations") or []:
        if isinstance(value, dict):
            filename = value.get("file") or value.get("doc_id") or "policy"
            section = value.get("section") or value.get("section_number") or "?"
            value = f"{filename} §{section}"
        reference = str(value).strip().strip("[]")
        if reference and reference not in refs:
            refs.append(reference)
    if refs:
        chips = "".join(
            f'<span class="source-chip">[{html.escape(reference)}]</span>'
            for reference in refs
        )
        with st.expander(f"Policy source · {len(refs)}", expanded=True):
            st.markdown(f'<div class="source-list">{chips}</div>', unsafe_allow_html=True)
    elif item.get("refused"):
        st.caption("Policy refusal · no unsupported rule was supplied")
    if smalltalk:
        st.info("Greeting handled locally. No policy search or model call was made.")
        return
    _render_trust_mode(item)
    _render_model_selection(item)

    placeholder = bool(item.get("placeholder_pricing"))
    latency = item.get("latency_ms")
    latency_display = (
        f"{float(latency):,.0f} ms" if isinstance(latency, (int, float)) else "—"
    )
    if placeholder:
        model_cost = _groq_token_cost(item)
        if model_cost is not None:
            st.metric("Groq API cost", fmt_money(model_cost[0], model_cost[1]))
            st.caption("Groq model charge for this turn. Full ParchiAi cost includes additional local allocations.")
        else:
            st.metric("Groq API cost", "Unavailable")
            st.caption("Provider token usage is unavailable for this turn.")
    else:
        st.metric("This turn", _display_cost(item))
    st.caption(f"Response time · {latency_display}")

    costs = item.get("stage_costs") or []
    if placeholder:
        st.caption("Full cost is unavailable until local-compute and infrastructure allocations are reportable.")
        model_cost = _groq_token_cost(item)
        if costs and model_cost is not None:
            model_stages = {"rewrite", "generate", "verify", "context_compress"}
            rows = []
            for stage in costs:
                if (
                    stage.get("stage") not in model_stages
                    or stage.get("token_source") != "provider"
                    or int(stage.get("input_tokens") or 0) + int(stage.get("output_tokens") or 0) <= 0
                ):
                    continue
                rows.append({
                    "Model stage": stage.get("stage", "—"),
                    "Input tokens": stage.get("input_tokens", 0),
                    "Output tokens": stage.get("output_tokens", 0),
                    "Groq token cost": fmt_money(
                        float(stage["cost_inr"]),
                        float(stage["cost_usd"]),
                    ),
                })
            if rows:
                with st.expander("Groq token-stage detail · partial", expanded=False):
                    st.dataframe(rows, hide_index=True, width="stretch")
                    st.caption(
                        "Provider token charges only; excludes local embedding, reranking, host, and ingestion."
                    )
    else:
        st.markdown(
            _stage_bar(costs, reportable=True),
            unsafe_allow_html=True,
        )
    if costs and not placeholder:
        with st.expander("Stage details", expanded=False):
            rows = []
            for stage in costs:
                if placeholder:
                    stage_display = "TBD"
                elif isinstance(stage.get("cost_inr"), (int, float)) and isinstance(
                    stage.get("cost_usd"), (int, float)
                ):
                    stage_display = stage.get("cost_display") or fmt_money(
                        float(stage["cost_inr"]), float(stage["cost_usd"])
                    )
                else:
                    stage_display = "TBD"
                rows.append({
                    "Stage": stage.get("stage", "—"),
                    "Input tokens": stage.get("input_tokens", 0),
                    "Output tokens": stage.get("output_tokens", 0),
                    "Cost": stage_display,
                    "Latency": (
                        f"{float(stage['latency_ms']):,.1f} ms"
                        if isinstance(stage.get("latency_ms"), (int, float)) else "—"
                    ),
                    "Cache": "Hit" if stage.get("cache_hit") else "—",
                    "Route": "Escalated" if stage.get("escalated") else "—",
                    "Tokens": stage.get("token_source", "n/a"),
                })
            st.dataframe(rows, hide_index=True, width="stretch")


def _comparison(current: dict | None, shadow: dict | None):
    if not current:
        st.info("Ask a question to compare the current turn across profiles.")
        return
    normal_col, shadow_col = st.columns(2)
    with normal_col:
        st.markdown(
            f'<div class="comparison-label">NORMAL · '
            f'{html.escape(str(current.get("profile", "current")).upper())}</div>',
            unsafe_allow_html=True,
        )
        st.metric("Turn cost", _display_cost(current))
        current_latency = current.get("latency_ms")
        st.metric(
            "Response time",
            f"{float(current_latency):,.0f} ms"
            if isinstance(current_latency, (int, float)) else "TBD",
        )
        st.caption("This turn updates the conversation.")
    with shadow_col:
        st.markdown(
            f'<div class="comparison-label shadow-label">SHADOW · '
            f'{html.escape(str((shadow or {}).get("profile", "other profile")).upper())}</div>',
            unsafe_allow_html=True,
        )
        if not shadow:
            st.info("Comparison is running or unavailable.")
        elif shadow.get("error"):
            st.warning("Shadow comparison unavailable. Normal chat is unaffected.")
        else:
            st.metric("Shadow turn cost", _display_cost(shadow))
            shadow_latency = shadow.get("latency_ms")
            st.metric(
                "Shadow response time",
                f"{float(shadow_latency):,.0f} ms"
                if isinstance(shadow_latency, (int, float)) else "TBD",
            )
            st.caption("Read-only · session state and cache are unchanged.")
            if shadow.get("placeholder_pricing"):
                st.caption(shadow.get("pricing_notice") or "PLACEHOLDER PRICING — NOT REPORTABLE")
            if shadow.get("answer"):
                with st.expander("Shadow answer", expanded=False):
                    st.markdown(str(shadow["answer"]))
                    _render_trust_mode(shadow)
                    _render_model_selection(shadow)
                    citations = shadow.get("citations") or []
                    if citations:
                        st.caption("Sources: " + " · ".join(
                            str(value).strip("[]") for value in citations
                        ))


def _headline_cards(summary: dict | None):
    profiles = (summary or {}).get("profiles") or {}
    baseline = profiles.get("baseline_mid") or {}
    optimized = profiles.get("optimized") or {}
    pricing_reportable = bool(summary and summary.get("pricing_reportable"))
    quality_reportable = bool(summary and summary.get("quality_reportable"))
    if not (pricing_reportable or quality_reportable):
        return
    baseline_cost = _display_mean_with_ci(baseline) if pricing_reportable else "TBD"
    optimized_cost = _display_mean_with_ci(optimized) if pricing_reportable else "TBD"
    accuracy_display = (
        _display_accuracy_with_ci(
            optimized.get("accuracy"),
            optimized.get("accuracy_ci95"),
        )
        if quality_reportable else "TBD"
    )
    saving_display = _display_paired_saving(summary) if pricing_reportable else "TBD"
    a, b, c, d = st.columns(4)
    with a:
        st.metric("Baseline mid cost", baseline_cost)
    with b:
        st.metric("Optimized cost", optimized_cost)
    with c:
        st.metric("Paired saving vs baseline_mid", saving_display)
    with d:
        st.metric("Accuracy (95% Wilson CI)", accuracy_display)


def _policy_change_panel(active_version: str) -> None:
    update = _read_output_json("update_cost.json")
    st.markdown("#### Policy Change Detector")
    if not update:
        st.info(
            "No incremental policy-update report is present. "
            "Run `python scripts/build_index.py --update` after an approved source change."
        )
        return
    update_version = str(update.get("policy_version") or "unknown")
    invalidated = int(update.get("cache_entries_invalidated", 0) or 0)
    if update_version == str(active_version):
        st.success(f"Indexed update matches configured policy version {active_version}.")
    else:
        st.warning(
            f"Update report is for {update_version}; the app is configured for "
            f"{active_version}. The report does not prove this update is active."
        )
    st.caption(
        f"Changed chunks: {update.get('chunks_changed', 0)} · "
        f"added: {update.get('chunks_added', 0)} · "
        f"removed: {update.get('chunks_removed', 0)} · "
        f"cache entries invalidated: {invalidated}"
    )
    if update.get("updated_at"):
        st.caption(f"Detected/indexed at {update['updated_at']} (UTC).")
    changes = update.get("rule_changes") or []
    if changes:
        for change in changes:
            label = (
                f"{change.get('document', 'policy')} §{change.get('section', '?')} · "
                f"{change.get('change_type', 'changed')}"
            )
            with st.expander(label, expanded=False):
                diff = change.get("diff") or []
                if diff:
                    st.code("\n".join(map(str, diff)), language="diff")
                else:
                    before = change.get("previous_text") or "(no previous text)"
                    after = change.get("updated_text") or "(removed)"
                    st.markdown("**Previous approved text**")
                    st.code(str(before))
                    st.markdown("**Updated indexed text**")
                    st.code(str(after))
    else:
        sections = update.get("sections_refreshed") or []
        st.caption(
            "Changed sections: " + (", ".join(map(str, sections)) if sections else "none detected")
        )
    if not update.get("pricing_reportable"):
        st.caption("Update allocation is not reportable until approved list prices and FX are configured.")


st.set_page_config(
    page_title="ParchiAi · Reimbursement assistant",
    page_icon="🧾",
    layout="wide",
    initial_sidebar_state="expanded",
)
_apply_styles()

if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())
if "chat_messages" not in st.session_state:
    st.session_state.chat_messages = []
if "last_turn" not in st.session_state:
    st.session_state.last_turn = None
if "shadow_turn" not in st.session_state:
    st.session_state.shadow_turn = None
if "last_prompt" not in st.session_state:
    st.session_state.last_prompt = None
st.session_state.setdefault("employee_grade", "L3")
st.session_state.setdefault("employee_city", "Bengaluru")
st.session_state.setdefault("answer_profile", "optimized")
st.session_state.setdefault("compare_profiles", False)
st.session_state.setdefault("active_page", "Home")
st.session_state.setdefault("pending_prompt", None)
st.session_state.setdefault("home_prompt", "")

health = None
try:
    health = _request("GET", "/health")
except Exception:
    health = None
api_state = "Online" if health and health.get("status") == "ok" else "Offline"
settings = load_settings()
policy_version = str(settings.get("policy_version", "v1.0"))

with st.sidebar:
    st.markdown(
        '<div class="sidebar-brand"><span class="sidebar-brand-mark">P</span>'
        '<span>ParchiAi</span></div>',
        unsafe_allow_html=True,
    )
    st.caption("Reimbursement policy assistant")
    active_page = st.radio(
        "Navigation",
        ["Home", "Conversation", "Evidence"],
        key="active_page",
        label_visibility="collapsed",
    )
    st.button(
        "＋  New conversation",
        type="primary",
        use_container_width=True,
        on_click=_start_new_conversation,
    )
    st.caption(f"Session · {st.session_state.session_id[:8]}")
    with st.expander("My employee profile", expanded=False):
        grade, home_city, profile, compare = _render_employee_controls()
    with st.expander("How it works", expanded=False):
        runtime = str((health or {}).get("stages", "unavailable")).casefold()
        provider_ready = bool((health or {}).get("provider_ready"))
        if runtime == "fake" and provider_ready:
            st.caption(
                "This local preview uses deterministic responses and does not call a model API."
            )
            st.markdown(
                "Groq settings are present. Restart with `STAGES=real` to enable provider calls."
            )
        elif runtime == "fake":
            st.caption(
                "Current engine: local deterministic preview. It does not call a model API, "
                "and its replies are not product accuracy evidence."
            )
            st.markdown(
                "For Groq, set `GROQ_API_KEY` and `GROQ_MODEL` in local `.env`, "
                "set `GROQ_BASE_URL=https://api.groq.com/openai/v1`, then set "
                "`PARCHIAI_PROVIDER=groq` and `STAGES=real`. Do not point the provider URL "
                "at this app's localhost API. With local/infrastructure rates still TBD, "
                "`ALLOW_PLACEHOLDER_PRICING=1` is required; full costs remain unavailable."
            )
        elif runtime == "real" and provider_ready:
            st.caption("Groq credentials and model are configured. Live requests may incur provider charges.")
        elif runtime == "real":
            st.caption(
                "Live stages are selected, but Groq needs `GROQ_API_KEY` and a `GROQ_MODEL` "
                "value in the backend environment."
            )
        else:
            st.caption("The API is offline, so no answers can be generated yet.")
        st.markdown(
            "Questions retrieve the active reimbursement policy, cite a section, "
            "and carry context across follow-ups. Trust Mode shows the supporting source."
        )
        st.caption("Keys stay in the backend environment; never enter them in the UI.")
    st.markdown(
        '<div class="sidebar-pricing">PLACEHOLDER PRICING — NOT REPORTABLE<br>'
        '<span>Local compute, host, and ingestion allocations remain TBD.</span></div>',
        unsafe_allow_html=True,
    )

provider_ready = bool((health or {}).get("provider_ready"))
live_stages = str((health or {}).get("stages", "")).casefold() == "real"
provider_state = (
    "Groq · configured" if provider_ready and live_stages else
    "Groq · setup needed" if live_stages else
    "Groq · preview"
)
_hero(api_state, profile, grade, home_city, policy_version, provider_state, active_page)

if active_page == "Home":
    _render_page_notices(health, api_state)
    home_main, home_rail = st.columns([1.75, 1], gap="large")
    with home_main:
        with st.container(key="home-chat-card"):
            st.markdown(
                '<div class="assistant-heading"><span class="assistant-mark">✦</span>'
                '<div><div class="assistant-title">Policy assistant</div>'
                '<div class="assistant-subtitle">Reimbursement answers, grounded in your policy</div></div></div>'
                '<div class="assistant-welcome">Hi there. What would you like to know?</div>'
                '<div class="assistant-copy">Ask about a reimbursement rule. Get a clear answer '
                'with a source section you can verify.</div>',
                unsafe_allow_html=True,
            )
            with st.form("home-ask-form", clear_on_submit=False):
                st.text_input(
                    "Ask a policy question",
                    key="home_prompt",
                    label_visibility="collapsed",
                    placeholder="Ask about hotels, meals, approvals, or claims…",
                )
                st.form_submit_button(
                    "Ask policy",
                    type="primary",
                    use_container_width=True,
                    on_click=_start_prompt_conversation,
                )
            st.markdown('<div class="suggestion-heading">Suggested questions</div>', unsafe_allow_html=True)
            suggestions = (
                ("Hotel reimbursement cap", "What is the hotel cap for my grade in Bengaluru?"),
                ("Meal allowance", "How much is the meal per diem for my grade?"),
                ("Approval requirements", "What approvals do I need before booking travel?"),
                ("Policy exception", "Can I claim an extra hotel night for the weekend?"),
            )
            for index, (label, question) in enumerate(suggestions):
                st.button(
                    label,
                    key=f"home-suggestion-{index}",
                    use_container_width=True,
                    on_click=_start_new_conversation,
                    args=(question,),
                )
            if st.session_state.chat_messages:
                st.button(
                    "Continue current conversation",
                    key="home-continue-conversation",
                    on_click=_continue_conversation,
                )
    with home_rail:
        _render_profile_card(grade, home_city, profile)
        st.markdown(
            '<div class="rail-card"><div class="rail-card-title">Why it stands out</div>'
            '<div class="rail-list-item"><span>01</span><div><strong>Policy citations</strong>'
            '<small>See the rule and section behind each factual answer.</small></div></div>'
            '<div class="rail-list-item"><span>02</span><div><strong>Employee-aware</strong>'
            '<small>Grade, home city, and follow-up context stay together.</small></div></div>'
            '<div class="rail-list-item"><span>03</span><div><strong>No unsupported guesses</strong>'
            '<small>If policy is silent, the assistant says so.</small></div></div></div>',
            unsafe_allow_html=True,
        )
        provider_copy = (
            "<strong>Groq configured.</strong> Requests may incur charges; "
            "full costs remain unavailable until local and infrastructure allocations are verified."
            if live_stages and provider_ready else
            "<strong>Groq selected.</strong> This preview makes no provider calls. "
            "Keep the key in backend `.env`; never paste it here."
        )
        st.markdown(f'<div class="provider-note">{provider_copy}</div>', unsafe_allow_html=True)

elif active_page == "Conversation":
    _render_page_notices(health, api_state)
    chat_col, insight_col = st.columns([1.75, 1], gap="large")
    with chat_col:
        st.markdown('<span class="chat-layout-anchor" aria-hidden="true"></span>', unsafe_allow_html=True)
        st.markdown('<div class="section-heading">Conversation</div>', unsafe_allow_html=True)
        if not st.session_state.chat_messages:
            st.markdown(
                """
                <div class="welcome-card">
                  <div class="welcome-art" aria-hidden="true"></div>
                  <div class="welcome-title">Welcome to ParchiAi</div>
                  <div class="welcome-copy">
                    Ask about reimbursement limits, required approvals, or what to do next.
                    Answers include policy citations; uncovered topics are clearly refused.
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.caption("Try one:")
            suggestion_cols = st.columns(3)
            suggestions = (
                ("Hotel cap", "What is the hotel cap for L3 in Bengaluru?"),
                ("Meal allowance", "How much meal per diem can an L3 claim in Bengaluru?"),
                ("Weekend approval", "Can I book an extra hotel night for the weekend in Bengaluru?"),
            )
            starter_prompt = None
            for column, (label, question) in zip(suggestion_cols, suggestions):
                with column:
                    if st.button(label, key=f"starter-{label}", use_container_width=True):
                        starter_prompt = question
        else:
            starter_prompt = None
        for message in st.session_state.chat_messages:
            with st.chat_message(message["role"]):
                if message.get("turn"):
                    _show_turn(message["turn"])
                else:
                    st.markdown(message["content"])

        prompt = st.chat_input(
            "Ask about hotels, meals, approvals, or claims…",
            key="chat_composer",
        )
        pending_prompt = st.session_state.pop("pending_prompt", None)
        prompt = prompt or starter_prompt or pending_prompt
        if prompt:
            st.session_state.chat_messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)
            try:
                payload = _request(
                    "POST",
                    "/chat",
                    json={
                        "session_id": st.session_state.session_id,
                        "message": prompt,
                        "grade": grade,
                        "home_city": home_city,
                        "profile": profile,
                    },
                )
                st.session_state.session_id = payload["session_id"]
                st.session_state.last_turn = payload
                st.session_state.last_prompt = prompt
                st.session_state.shadow_turn = None
                st.session_state.chat_messages.append(
                    {"role": "assistant", "content": payload["answer"], "turn": payload}
                )
                with st.chat_message("assistant"):
                    _show_turn(payload)
                if compare:
                    try:
                        st.session_state.shadow_turn = _request(
                            "POST",
                            "/shadow",
                            json={
                                "session_id": st.session_state.session_id,
                                "message": prompt,
                                "profile": profile,
                            },
                        )
                    except Exception:
                        st.session_state.shadow_turn = {"error": "unavailable"}
            except Exception:
                st.error("Couldn’t complete this turn. Check the API connection and try again.")

        if compare and st.session_state.last_turn and st.session_state.shadow_turn is None:
            try:
                st.session_state.shadow_turn = _request(
                    "POST",
                    "/shadow",
                    json={
                        "session_id": st.session_state.session_id,
                        "message": st.session_state.last_prompt,
                        "profile": st.session_state.last_turn.get("profile", profile),
                    },
                )
            except Exception:
                st.session_state.shadow_turn = {"error": "unavailable"}

    with insight_col:
        st.markdown('<span class="chat-layout-anchor" aria-hidden="true"></span>', unsafe_allow_html=True)
        _render_profile_card(grade, home_city, profile)
        st.markdown('<div class="section-heading">Turn insights</div>', unsafe_allow_html=True)
        if st.session_state.last_turn:
            turn = st.session_state.last_turn
            _turn_badges(turn)
            if (turn.get("trace") or {}).get("route") == "smalltalk":
                st.info(
                    "Greeting only · no policy search or model call was needed. "
                    "Ask about a reimbursement rule to retrieve evidence."
                )
            else:
                _live_cost_and_budget(turn)
                st.markdown(
                    _stage_bar(
                        turn.get("stage_costs") or [],
                        reportable=not bool(turn.get("placeholder_pricing")),
                    ),
                    unsafe_allow_html=True,
                )
            if compare:
                st.markdown("#### Profile comparison")
                _comparison(turn, st.session_state.shadow_turn)
            else:
                st.caption("Turn-level costs and citations are shown with each answer.")
        else:
            st.markdown(
                '<div class="insight-empty"><div class="insight-icon" aria-hidden="true">P</div>'
                'Send a reimbursement question to see policy proof, selected model, '
                'response time, cache status, and cost availability.</div>',
                unsafe_allow_html=True,
            )
        st.markdown(
            '<div class="sidebar-note">Shadow comparisons are read-only and excluded from '
            'the saved conversation total.</div>',
            unsafe_allow_html=True,
        )

elif active_page == "Evidence":
    _render_page_notices(health, api_state)
    st.markdown('<div class="section-heading">Evidence & measurements</div>', unsafe_allow_html=True)
    if hasattr(st, "fragment"):
        st.fragment(run_every="10s")(_render_live_usage_panel)()
    else:
        _render_live_usage_panel()

    summary = _read_output_json("eval_summary.json")
    optimized_eval = _read_output_json("eval_optimized.json")
    ablation_data = _read_output_json("ablation.json")
    cache_curve_data = _read_output_json("cache_curve.json")
    report_path = OUT_DIR / "cost_report.md"
    if summary and not summary.get("pricing_reportable"):
        st.warning("PLACEHOLDER PRICING — NOT REPORTABLE · Cost claims remain TBD.")
    if optimized_eval and not optimized_eval.get("eval_frozen"):
        st.warning("Evaluation output is not tied to the approved frozen checksum.")
    if optimized_eval and optimized_eval.get("llm_mode") == "fake":
        st.warning("FakeLLM/Fake-stage output is test-only, not product accuracy evidence.")
    if summary is not None:
        st.caption(
            f"Held-out test-split runs logged: {int(summary.get('test_split_run_count', 0) or 0)}"
        )
    if not summary and not optimized_eval and not report_path.exists():
        st.info("No reportable evidence artifacts yet. Missing metrics are shown as TBD.")

    _headline_cards(summary)
    st.markdown("#### Cost vs Accuracy Dashboard")
    st.caption(
        "Normal AI = baseline_mid; CodeRed = optimized. Accuracy is shown only "
        "for frozen live/replay evaluations; unsupported measurements remain TBD."
    )
    if summary and (
        summary.get("pricing_reportable") or summary.get("quality_reportable")
    ):
        st.dataframe(_cost_accuracy_rows(summary), hide_index=True, width="stretch")
    else:
        st.info(
            "Normal AI vs CodeRed metrics are not available yet. Run a complete "
            "frozen live/replay evaluation with approved pricing; Fake/test runs "
            "remain diagnostics, not product results."
        )
    _policy_change_panel(policy_version)
    pareto_path = OUT_DIR / "pareto.png"
    if pareto_path.exists() and summary and summary.get("pricing_reportable") and summary.get("quality_reportable"):
        with st.expander("Saved evaluation Pareto chart", expanded=False):
            st.image(
                str(pareto_path),
                width="stretch",
                caption="Static evaluation artifact; live model usage is charted above.",
            )
    for baseline_name, paired_key in (
        ("baseline_mid", "paired_accuracy_optimized_minus_baseline_mid"),
        ("baseline_frontier", "paired_accuracy_optimized_minus_baseline_frontier"),
    ):
        paired_accuracy = (summary or {}).get(paired_key)
        if isinstance(paired_accuracy, dict) and isinstance(paired_accuracy.get("ci95"), dict):
            interval = paired_accuracy["ci95"]
            st.caption(
                f"Optimized − {baseline_name} accuracy: "
                f"{paired_accuracy['difference_optimized_minus_baseline'] * 100:+.1f} pp "
                f"(95% paired bootstrap CI {interval['low'] * 100:+.1f} to "
                f"{interval['high'] * 100:+.1f} pp; exact McNemar "
                f"p={paired_accuracy['mcnemar_exact_p']:.4g}; "
                f"{paired_accuracy['n']} matched questions)."
            )
    frontier_saving = _display_paired_saving(summary, "baseline_frontier")
    if frontier_saving != "TBD":
        st.caption(f"Paired saving vs baseline_frontier: {frontier_saving}")
    stage_panel, headline_panel = st.columns([1.15, 1], gap="large")
    with stage_panel:
        st.markdown("#### Cost by stage")
        stage_totals = (optimized_eval or {}).get("stage_totals") or {}
        if stage_totals:
            rows = []
            for stage in STAGES:
                values = stage_totals.get(stage) or {}
                inr_mean = values.get("mean_cost_inr_per_conversation")
                usd_mean = values.get("mean_cost_usd_per_conversation")
                inr_ci, usd_ci = values.get("mean_cost_inr_ci95"), values.get("mean_cost_usd_ci95")
                stage_cost = "TBD"
                if (
                    optimized_eval.get("pricing_reportable")
                    and isinstance(inr_mean, (int, float))
                    and isinstance(usd_mean, (int, float))
                    and isinstance(inr_ci, dict) and isinstance(usd_ci, dict)
                ):
                    stage_cost = (
                        f"{fmt_money(inr_mean, usd_mean)} "
                        f"(95% bootstrap CI {fmt_money(inr_ci['low'], usd_ci['low'])}–"
                        f"{fmt_money(inr_ci['high'], usd_ci['high'])})"
                    )
                rows.append({
                    "Stage": stage,
                    "Mean cost per conversation": stage_cost,
                    "Rows": values.get("rows", 0),
                    "Input tokens": values.get("input_tokens", 0),
                    "Output tokens": values.get("output_tokens", 0),
                })
            st.dataframe(rows, hide_index=True, width="stretch")
        else:
            st.info("No stage report yet · costs are TBD.")

    with headline_panel:
        st.markdown("#### Cost report")
        if report_path.exists():
            with st.expander("View full cost report", expanded=False):
                st.markdown(report_path.read_text(encoding="utf-8"))
        else:
            st.info("No `out/cost_report.md` yet · headline savings remain TBD.")

    ablation_panel, quality_panel = st.columns(2, gap="large")
    with ablation_panel:
        st.markdown("#### Ablation comparison")
        rows = (ablation_data or {}).get("ablations") or []
        if rows:
            st.dataframe(
                [
                    {
                        "Ablation": row.get("ablation"),
                        "Marginal saving": row.get("marginal_saving_vs_optimized_display", "TBD"),
                        "Accuracy delta": row.get("accuracy_delta_display", "TBD"),
                    }
                    for row in rows
                ],
                hide_index=True,
                width="stretch",
            )
        else:
            st.info("No ablation results yet · values are TBD.")
        if cache_curve_data:
            caveat = cache_curve_data.get("paraphrase_pair_caveat")
            if caveat:
                st.caption(caveat)
            selected_threshold = cache_curve_data.get("chosen_threshold") or cache_curve_data.get("threshold")
            if selected_threshold is not None:
                st.caption(f"Configured similarity threshold: {selected_threshold}")
            curve_svg = OUT_DIR / "cache_curve.svg"
            if curve_svg.exists() and cache_curve_data.get("pricing_reportable"):
                with st.expander("Saved cache threshold sweep", expanded=False):
                    st.image(str(curve_svg), caption="Static evaluation artifact · paraphrase pairs only")
            else:
                st.caption("Cache sweep data exists; chart image is not available.")
        else:
            st.caption("Cache hit rate is TBD until the paraphrase-pair sweep is available.")

    with quality_panel:
        st.markdown("#### Accuracy by question type")
        by_type = (optimized_eval or {}).get("aggregate", {}).get("by_type") or {}
        quality_reportable = bool(
            optimized_eval
            and optimized_eval.get("eval_frozen")
            and optimized_eval.get("llm_mode") in {"live", "replay"}
        )
        if by_type:
            quality_rows = []
            for kind in (
                "single_turn", "multi_turn", "clarification",
                "out_of_policy", "paraphrase", "exception",
            ):
                stats = by_type.get(kind) or {}
                count = int(stats.get("count", 0) or 0)
                accuracy = (
                    _display_accuracy_with_ci(
                        int(stats.get("correct", 0)) / count,
                        stats.get("accuracy_ci95"),
                    )
                    if quality_reportable and count else "TBD"
                )
                quality_rows.append({
                    "Question type": kind.replace("_", " ").title(),
                    "Accuracy (95% Wilson CI)": accuracy,
                    "Questions": count if count else "—",
                })
            st.dataframe(quality_rows, hide_index=True, width="stretch")
        else:
            st.info("No quality report yet · accuracy remains TBD.")
        by_route = (optimized_eval or {}).get("aggregate", {}).get("by_route") or {}
        if by_route:
            route_rows = []
            for route_name in ("tier0", "llm"):
                stats = by_route.get(route_name) or {}
                count = int(stats.get("count", 0) or 0)
                route_accuracy = (
                    _display_accuracy_with_ci(
                        int(stats.get("correct", 0)) / count,
                        stats.get("accuracy_ci95"),
                    )
                    if quality_reportable and count else "TBD"
                )
                route_rows.append({
                    "Final answer route": route_name,
                    "Accuracy (95% Wilson CI)": route_accuracy,
                    "Questions": count if count else "—",
                })
            st.markdown("##### Accuracy by final-answer route")
            st.dataframe(route_rows, hide_index=True, width="stretch")
        route_turns = (optimized_eval or {}).get("aggregate", {}).get("route_turns") or {}
        turn_count = int(route_turns.get("total", 0) or 0)
        tier0_turn_ci = route_turns.get("tier0_share_ci95")
        if turn_count and isinstance(tier0_turn_ci, dict):
            st.caption(
                f"Tier-0 handled {int(route_turns.get('tier0', 0))}/{turn_count} user turns "
                f"({float(route_turns.get('tier0_share', 0)):.1%}; 95% Wilson CI "
                f"{tier0_turn_ci['low']:.1%}–{tier0_turn_ci['high']:.1%})."
            )
        grounded = (optimized_eval or {}).get("aggregate", {}).get("grounded")
        st.metric(
            "Grounded answers (95% Wilson CI)",
            _display_accuracy_with_ci(
                grounded,
                (optimized_eval or {}).get("aggregate", {}).get("grounded_ci95"),
            ) if quality_reportable else "TBD",
        )
        st.caption(
            "Wilson intervals show a plausible range for accuracy proportions; "
            "bootstrap intervals resample conversations to show mean-cost uncertainty."
        )
