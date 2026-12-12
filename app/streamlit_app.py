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


def _live_cost_and_budget(item: dict) -> None:
    """Show the current turn meter beside the fixed five-turn budget bar."""
    live_col, budget_col = st.columns(2)
    with live_col:
        st.metric("Latest turn cost", _display_cost(item))
    with budget_col:
        cost, turn_count = _five_turn_block_cost(
            st.session_state.get("chat_messages", [])
        )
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
        return '<div class="stagebar-empty">Stage costs are TBD until pricing is reportable.</div>'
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
    with st.expander(f"Sources · {len(refs)}", expanded=False):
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
    if (item.get("trace") or {}).get("pii_masked"):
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
    if item.get("placeholder_pricing"):
        badges.append(("warning", "Not reportable"))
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
          --ink: #14263d;
          --muted: #64748b;
          --teal: #167d78;
          --teal-soft: #e7f5f3;
          --line: #e2e8f0;
          --canvas: #f5f8fc;
          --paper: #ffffff;
        }
        .stApp {
          --text-color: #14263d;
          --background-color: #f5f8fc;
          --secondary-background-color: #eef3f8;
          --primary-color: #167d78;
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
          color:#14263d !important;
        }
        [data-testid="stCaptionContainer"] p { color:#64748b !important; }
        [data-testid="stAppViewContainer"] { background: var(--canvas); }
        [data-testid="stHeader"] { background: rgba(245,248,252,.92); }
        [data-testid="stMainBlockContainer"] {
          max-width: 1500px;
          padding-top: 1.25rem;
          padding-bottom: 2.5rem;
        }
        [data-testid="stSidebar"] {
          min-width: 270px !important;
          max-width: 270px !important;
          background: #eef3f8;
          border-right: 1px solid var(--line);
        }
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h1,
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h2,
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h3,
        [data-testid="stSidebar"] [data-testid="stWidgetLabel"] p,
        [data-testid="stSidebar"] [data-testid="stCheckbox"] label,
        [data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {
          color: #14263d !important;
        }
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h3 {
          color: var(--ink);
          letter-spacing: -.02em;
        }
        [data-testid="stSidebar"] [data-baseweb="select"] > div {
          background:#ffffff !important;
          color:#14263d !important;
          border:1px solid #cbd8e4 !important;
          border-radius:10px !important;
        }
        [data-testid="stSidebar"] [data-baseweb="select"] input {
          color:#14263d !important;
        }
        [data-testid="stSidebar"] [data-testid="stButton"] button {
          color:#243b53 !important;
          background:#ffffff !important;
          border:1px solid #cbd8e4 !important;
        }
        .hero {
          display:flex; align-items:center; justify-content:space-between; gap:1rem;
          background:linear-gradient(105deg,#ffffff 68%,#f0f8f7);
          border:1px solid var(--line); border-radius:18px;
          padding:1.15rem 1.35rem; margin:.25rem 0 1.1rem 0;
          box-shadow:0 4px 18px rgba(20,38,61,.04);
        }
        .hero-brand { display:flex; align-items:center; gap:.9rem; min-width:0; }
        .brand-mark {
          width:44px; height:44px; border-radius:13px; display:grid; place-items:center;
          color:white; background:var(--teal); font-weight:800; font-size:1.05rem;
          box-shadow:0 5px 12px rgba(22,125,120,.18);
        }
        .hero-title { color:var(--ink); font-size:1.2rem; font-weight:750; line-height:1.25; }
        .hero-subtitle { color:var(--muted); font-size:.84rem; margin-top:.18rem; }
        .hero-meta { display:flex; align-items:center; justify-content:flex-end; gap:.5rem; flex-wrap:wrap; }
        .status-pill {
          display:inline-flex; align-items:center; border-radius:999px; padding:.32rem .68rem;
          font-size:.76rem; font-weight:650; border:1px solid var(--line); background:#f8fafc;
          color:#425466; white-space:nowrap;
        }
        .status-pill.success { background:#e8f6ef; color:#176344; border-color:#c8ead8; }
        .status-pill.warning { background:#fff6df; color:#815c12; border-color:#f1dfac; }
        .status-pill.shadow { background:#f1edfb; color:#5b4b87; border-color:#ddd4f2; }
        .status-pill.neutral { background:#edf4f8; color:#476273; border-color:#d8e5ec; }
        .badge-row { display:flex; flex-wrap:wrap; gap:.4rem; margin:.45rem 0 .65rem; }
        .source-list { display:flex; flex-wrap:wrap; gap:.4rem; }
        .source-chip {
          display:inline-block; color:#176a67; background:var(--teal-soft);
          border:1px solid #cce8e4; border-radius:999px; padding:.35rem .65rem;
          font-size:.82rem; font-weight:600;
        }
        .stagebar {
          display:flex; width:100%; height:12px; border-radius:999px;
          overflow:hidden; background:#e8edf3; margin:.55rem 0 .2rem;
        }
        .stagebar-empty {
          color:var(--muted); background:#f8fafc; border:1px dashed #d4dee8;
          border-radius:10px; padding:.55rem .7rem; font-size:.82rem;
        }
        .section-heading { color:var(--ink); font-size:1.02rem; font-weight:700; margin:.15rem 0 .7rem; }
        .welcome-card {
          position:relative; overflow:hidden;
          border:1px solid var(--line); border-radius:16px; background:var(--paper);
          padding:1.15rem 1.25rem; margin:.3rem 0 1rem;
          box-shadow:0 5px 18px rgba(20,38,61,.035);
        }
        .welcome-title { position:relative; z-index:1; font-weight:720; color:var(--ink); font-size:1.02rem; margin-bottom:.25rem; }
        .welcome-copy { position:relative; z-index:1; color:var(--muted); font-size:.9rem; line-height:1.5; }
        .suggestion-row { display:flex; flex-wrap:wrap; gap:.45rem; margin-top:.8rem; }
        .suggestion-chip {
          border:1px solid #d7e5e8; background:#f3faf9; color:#306965;
          border-radius:999px; padding:.3rem .62rem; font-size:.78rem;
        }
        .welcome-art {
          position:absolute; right:1.1rem; top:.8rem; width:54px; height:62px;
          border:1px solid #cfe5e2; border-radius:12px; background:#f4fbfa;
          transform:rotate(7deg); opacity:.8; box-shadow:0 5px 12px rgba(22,125,120,.08);
        }
        .welcome-art:before {
          content:"₹"; position:absolute; top:7px; left:9px; width:25px; height:25px;
          display:grid; place-items:center; border-radius:8px; background:#dff2ef;
          color:#167d78; font-size:1rem; font-weight:800;
        }
        .welcome-art:after {
          content:""; position:absolute; left:10px; right:9px; bottom:11px; height:13px;
          border-top:2px solid #b9dcd7; border-bottom:2px solid #b9dcd7;
        }
        .insight-icon {
          display:grid; place-items:center; width:34px; height:34px; margin-bottom:.55rem;
          border-radius:11px; background:#e7f5f3; color:#167d78; font-weight:800;
        }
        .comparison-label {
          color:#475569; font-size:.72rem; font-weight:750; letter-spacing:.08em;
          padding-bottom:.3rem; border-bottom:1px solid var(--line); margin-bottom:.5rem;
        }
        .shadow-label { color:#5b4b87; }
        .sidebar-note {
          color:var(--muted); font-size:.78rem; line-height:1.45;
          border-top:1px solid var(--line); padding-top:.7rem; margin-top:.7rem;
        }
        .notice {
          display:flex; align-items:flex-start; gap:.7rem; border-radius:12px;
          padding:.7rem .9rem; margin:.45rem 0; border:1px solid var(--line);
          background:#fff; color:#243b53; font-size:.88rem;
        }
        .notice.warning { background:#fff8e8; border-color:#f1dfac; color:#684b0d; }
        .notice.error { background:#fff0ef; border-color:#f2c7c3; color:#7e2e28; }
        .notice.info { background:#eef6f8; border-color:#d5e7eb; color:#284b5b; }
        .notice-icon {
          display:grid; place-items:center; flex:0 0 1.35rem; height:1.35rem;
          border-radius:50%; font-weight:800; background:rgba(20,38,61,.08);
        }
        .notice-detail { margin-top:.12rem; font-size:.82rem; opacity:.9; line-height:1.4; }
        .insight-empty {
          border:1px dashed #cbd8e4; border-radius:14px; padding:.9rem;
          background:#fff; color:#526579; font-size:.86rem; line-height:1.45;
        }
        div[data-testid="stChatMessage"] {
          border:1px solid var(--line); border-radius:15px; padding:.6rem .8rem;
          background:var(--paper); box-shadow:0 2px 8px rgba(20,38,61,.025);
        }
        div[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {
          background:#eef6f7;
        }
        div[data-testid="stMetric"] {
          background:var(--paper); border:1px solid var(--line); border-radius:13px;
          padding:.65rem .8rem;
        }
        div[data-testid="stMetricLabel"],
        [data-testid="stMetricLabel"],
        [data-testid="stMetricLabel"] *,
        [data-testid="stMetricLabel"] p { color:#536579 !important; }
        div[data-testid="stMetricValue"],
        div[data-testid="stMetricValue"] p,
        div[data-testid="stMetricValue"] span {
          color:#14263d !important;
        }
        [data-testid="stAlert"] p,
        [data-testid="stAlert"] [data-testid="stMarkdownContainer"] {
          color:#243b53 !important;
        }
        [data-testid="stChatInput"] [data-baseweb="textarea"] {
          background:#ffffff !important;
          border:1px solid #cbd8e4 !important;
          border-radius:12px !important;
        }
        [data-testid="stChatInput"] > div,
        [data-testid="stChatInput"] [data-baseweb="base-input"] {
          background:#ffffff !important;
        }
        [data-testid="stChatInput"] [data-testid="stChatInputTextArea"] {
          background:#ffffff !important;
          color:#14263d !important;
          caret-color:#167d78 !important;
          -webkit-text-fill-color:#14263d !important;
          border:0 !important;
        }
        [data-testid="stChatInput"] [data-testid="stChatInputTextArea"]::placeholder {
          color:#64748b !important;
          opacity:1 !important;
        }
        [data-testid="stChatInput"] [data-testid="stChatInputSubmitButton"] {
          color:#ffffff !important;
          background:#167d78 !important;
        }
        div[data-testid="stTabs"] button { font-weight:650; }
        div[data-testid="stTabs"] button p { color:#536579 !important; }
        div[data-testid="stTabs"] button[aria-selected="true"] {
          color:var(--teal); border-bottom-color:var(--teal);
        }
        div[data-testid="stTabs"] button[aria-selected="true"] p { color:var(--teal) !important; }
        div[data-testid="stExpander"] {
          border:1px solid var(--line); border-radius:12px; background:var(--paper);
        }
        div[data-testid="stExpander"] summary,
        div[data-testid="stExpander"] summary span,
        div[data-testid="stExpander"] summary p {
          color:#243b53 !important;
        }
        div[data-testid="stButton"] button {
          border-radius:10px; border-color:#cbd8e4; color:#243b53;
          background:#ffffff; font-weight:600; min-height:2.55rem;
        }
        div[data-testid="stButton"] button[kind="primary"] {
          background:var(--teal); border-color:var(--teal); color:white;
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


def _hero(api_state: str, profile: str, grade: str, city: str, policy_version: str):
    status_class = "success" if api_state == "Online" else "warning"
    status_label = "API online" if api_state == "Online" else "API offline"
    st.markdown(
        f"""
        <div class="hero">
          <div class="hero-brand">
            <div class="brand-mark">P</div>
            <div>
              <div class="hero-title">ParchiAi</div>
              <div class="hero-subtitle">Policy-grounded answers · citations included</div>
            </div>
          </div>
          <div class="hero-meta">
            <span class="status-pill {status_class}">{status_label}</span>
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
    if item.get("placeholder_pricing"):
        badges.append(("warning", "Not reportable"))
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
        with st.expander(f"Sources · {len(refs)}", expanded=False):
            st.markdown(f'<div class="source-list">{chips}</div>', unsafe_allow_html=True)
    elif item.get("refused"):
        st.caption("Policy refusal · no unsupported rule was supplied")
    _render_trust_mode(item)
    _render_model_selection(item)

    placeholder = bool(item.get("placeholder_pricing"))
    total_display = "TBD" if placeholder else (
        _display_cost(item) if item else "TBD"
    )
    latency = item.get("latency_ms")
    latency_display = (
        f"{float(latency):,.0f} ms" if isinstance(latency, (int, float)) else "—"
    )
    st.metric("This turn", total_display)
    st.caption(f"Response time · {latency_display}")

    costs = item.get("stage_costs") or []
    st.markdown(
        _stage_bar(costs, reportable=not placeholder),
        unsafe_allow_html=True,
    )
    if costs:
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
    if placeholder:
        st.warning(item.get("pricing_notice") or "PLACEHOLDER PRICING — NOT REPORTABLE")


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

with st.sidebar:
    st.markdown("### Employee")
    st.caption("Personalize policy answers for this conversation.")
    grade = st.selectbox("Grade", ["L1", "L2", "L3", "L4"], index=2)
    home_city = st.selectbox("Home city", CITY_OPTIONS, index=0)
    st.markdown("---")
    profile = st.selectbox("Answer profile", ["optimized", "baseline"], index=0)
    compare = st.toggle("Compare with other profile", value=False)
    st.caption(f"Conversation · {st.session_state.session_id[:8]}")
    if st.button("＋  New conversation", use_container_width=True):
        st.session_state.session_id = str(uuid.uuid4())
        st.session_state.chat_messages = []
        st.session_state.last_turn = None
        st.session_state.shadow_turn = None
        st.session_state.last_prompt = None
        st.rerun()
    st.markdown(
        '<div class="sidebar-note">Answers are grounded in the current reimbursement policy. '
        'If a rule is not covered, ParchiAi will say so.</div>',
        unsafe_allow_html=True,
    )

health = None
try:
    health = _request("GET", "/health")
except Exception:
    health = None
api_state = "Online" if health and health.get("status") == "ok" else "Offline"
settings = load_settings()
policy_version = str(settings.get("policy_version", "v1.0"))
_hero(api_state, profile, grade, home_city, policy_version)

if health and health.get("placeholder_pricing"):
    _notice(
        "warning",
        health.get("pricing_notice") or "PLACEHOLDER PRICING — NOT REPORTABLE",
        "Costs are TBD and must not be reported until approved list prices are configured.",
    )
if health and str(health.get("stages", "")).casefold() == "fake":
    _notice(
        "info",
        "TEST MODE · STAGES=fake",
        "Output is for interface checks only, not product accuracy or cost evidence.",
    )
if api_state == "Offline":
    _notice(
        "error",
        "API unavailable",
        "Start the local services, then retry your question.",
    )

chat_tab, evidence_tab = st.tabs(["Chat", "Evidence"])

with chat_tab:
    chat_col, insight_col = st.columns([1.75, 1], gap="large")
    with chat_col:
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
                  <div class="suggestion-row">
                    <span class="suggestion-chip">Hotel caps by city tier</span>
                    <span class="suggestion-chip">Meal per diem</span>
                    <span class="suggestion-chip">Required approval</span>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        for message in st.session_state.chat_messages:
            with st.chat_message(message["role"]):
                if message.get("turn"):
                    _show_turn(message["turn"])
                else:
                    st.markdown(message["content"])

        prompt = st.chat_input("Ask a reimbursement policy question…")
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
        st.markdown('<div class="section-heading">Turn insights</div>', unsafe_allow_html=True)
        if st.session_state.last_turn:
            turn = st.session_state.last_turn
            _live_cost_and_budget(turn)
            _turn_badges(turn)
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
                'Your latest turn’s cost, route, and cache status '
                'will appear here.</div>',
                unsafe_allow_html=True,
            )
        st.markdown(
            '<div class="sidebar-note">Shadow comparisons are read-only and excluded from '
            'the saved conversation total.</div>',
            unsafe_allow_html=True,
        )

with evidence_tab:
    st.markdown('<div class="section-heading">Evidence & measurements</div>', unsafe_allow_html=True)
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
    st.dataframe(_cost_accuracy_rows(summary), hide_index=True, width="stretch")
    _policy_change_panel(policy_version)
    pareto_path = OUT_DIR / "pareto.png"
    if pareto_path.exists():
        st.image(
            str(pareto_path),
            width="stretch",
            caption="Prompt 6 cost/accuracy operating points; see report for provenance and limitations.",
        )
    else:
        st.info("Pareto chart is unavailable until operating-point evidence is generated.")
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
            if curve_svg.exists():
                st.image(str(curve_svg), caption="Cache threshold sweep · paraphrase pairs only")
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
