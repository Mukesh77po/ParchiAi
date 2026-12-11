"""OWNER: B — local Streamlit chat and evidence shell."""
from __future__ import annotations

import html
import os
import uuid

import httpx
import streamlit as st


API_URL = os.getenv("PARCHIAI_API_URL", "http://127.0.0.1:8000").rstrip("/")
CITY_OPTIONS = [
    "Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Chennai", "Pune",
    "Kolkata", "Ahmedabad", "Jaipur", "Lucknow", "Kochi", "Indore",
]


def _request(method: str, path: str, **kwargs):
    with httpx.Client(timeout=90.0) as client:
        response = client.request(method, f"{API_URL}{path}", **kwargs)
    response.raise_for_status()
    return response.json()


def _stage_bar(stage_costs: list[dict]) -> str:
    costs = [
        (
            str(item.get("stage", "")),
            max(0.0, float(item.get("cost_inr", 0) or 0)),
            str(item.get("cost_display", "TBD")),
        )
        for item in stage_costs
    ]
    total = sum(value for _, value, _ in costs)
    if total <= 0:
        return '<div class="stagebar-empty">No priced stage data yet.</div>'
    segments = []
    colors = (
        "#1565c0", "#00897b", "#7e57c2", "#ef6c00", "#c62828",
        "#6d4c41", "#039be5", "#8e24aa", "#546e7a", "#9e9d24",
    )
    for index, (stage, value, display) in enumerate(costs):
        if value <= 0:
            continue
        width = value / total * 100
        title = html.escape(f"{stage}: {display}")
        segments.append(
            f'<span title="{title}" style="display:inline-block;width:{width:.4f}%;'
            f'height:18px;background:{colors[index % len(colors)]}"></span>'
        )
    return (
        '<div style="display:flex;width:100%;border-radius:4px;overflow:hidden">'
        + "".join(segments)
        + "</div>"
    )


def _show_turn(item: dict):
    answer = item.get("answer", "")
    st.markdown(answer)
    badges = []
    if item.get("cache_hit"):
        badges.append("🟢 Cache hit")
    if item.get("escalated"):
        badges.append("⬆️ Escalated")
    if item.get("replayed"):
        badges.append("▶️ REPLAY")
    if item.get("refused"):
        badges.append("🛡️ Policy refusal")
    if badges:
        st.caption(" · ".join(badges))
    cost = item.get("total_cost_display", "₹0.00 ($0.0000)")
    st.metric("This turn", cost)
    costs = item.get("stage_costs", [])
    st.markdown(_stage_bar(costs), unsafe_allow_html=True)
    if costs:
        with st.expander("Stage costs"):
            st.dataframe(
                [
                    {
                        "stage": stage.get("stage"),
                        "cost": stage.get("cost_display"),
                        "latency_ms": round(float(stage.get("latency_ms", 0)), 2),
                        "cache_hit": stage.get("cache_hit"),
                        "escalated": stage.get("escalated"),
                    }
                    for stage in costs
                ],
                hide_index=True,
                width="stretch",
            )
    if item.get("placeholder_pricing"):
        st.warning(item.get("pricing_notice") or "PLACEHOLDER PRICING — NOT REPORTABLE")


st.set_page_config(page_title="ParchiAi", page_icon="🧾", layout="wide")
st.title("ParchiAi — reimbursement assistant")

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
    st.subheader("Employee")
    grade = st.selectbox("Grade", ["L1", "L2", "L3", "L4"], index=2)
    home_city = st.selectbox("Home city", CITY_OPTIONS, index=0)
    profile = st.selectbox("Stack profile", ["optimized", "baseline"], index=0)
    compare = st.toggle("Compare baseline ↔ optimized", value=False)
    st.caption(f"Session: {st.session_state.session_id[:8]}")
    if st.button("New conversation"):
        st.session_state.session_id = str(uuid.uuid4())
        st.session_state.chat_messages = []
        st.session_state.last_turn = None
        st.session_state.shadow_turn = None
        st.session_state.last_prompt = None
        st.rerun()

try:
    health = _request("GET", "/health")
    if health.get("placeholder_pricing"):
        st.warning(health.get("pricing_notice") or "PLACEHOLDER PRICING — NOT REPORTABLE")
except Exception as exc:
    health = None
    st.error(f"API unavailable at {API_URL}: {type(exc).__name__}")

chat_tab, evidence_tab = st.tabs(["Chat", "Evidence"])
with chat_tab:
    for message in st.session_state.chat_messages:
        with st.chat_message(message["role"]):
            if message.get("turn"):
                _show_turn(message["turn"])
            else:
                st.markdown(message["content"])
    prompt = st.chat_input("Ask about an eligible reimbursement…")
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
                except Exception as exc:
                    st.session_state.shadow_turn = {"error": type(exc).__name__}
            st.rerun()
        except Exception as exc:
            st.error(f"Chat request failed: {type(exc).__name__}: {exc}")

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
        except Exception as exc:
            st.session_state.shadow_turn = {"error": type(exc).__name__}
        st.rerun()

    if compare and st.session_state.last_turn:
        st.subheader("Profile comparison — current turn")
        shadow = st.session_state.shadow_turn or {}
        if shadow.get("error"):
            st.warning(f"Shadow run failed: {shadow['error']}")
        else:
            current_col, shadow_col = st.columns(2)
            with current_col:
                st.metric(
                    f"{st.session_state.last_turn.get('profile', profile)} (normal)",
                    st.session_state.last_turn.get("total_cost_display", "TBD"),
                )
            with shadow_col:
                other_profile = shadow.get("profile", "shadow")
                st.metric(
                    f"{other_profile} (shadow)",
                    shadow.get("total_cost_display", "TBD"),
                )
                if shadow.get("placeholder_pricing"):
                    st.caption(shadow.get("pricing_notice"))

with evidence_tab:
    st.subheader("Evidence")
    st.caption("Evidence panels are reserved for Round 3 reports.")
    first, second = st.columns(2)
    third, fourth = st.columns(2)
    with first:
        st.info("Cost by stage — not built yet")
    with second:
        st.info("Headline numbers — not built yet")
    with third:
        st.info("Ablation comparison — not built yet")
    with fourth:
        st.info("Accuracy by question type — not built yet")
