"""Run with streamlit run app/streamlit_app.py from the repository root."""

import json
import os
from html import escape
from pathlib import Path
from time import perf_counter
from zoneinfo import ZoneInfo

import streamlit as st

from flight_delay_prediction.__main__ import DEFAULT_CONFIG
from flight_delay_prediction.data.replay import RESULT_LIMIT, ReplayStore, flight_date, outcome_text
from flight_delay_prediction.data.study import load_study_config
from flight_delay_prediction.models.inference import InferenceService
from flight_delay_prediction.models.explain import explain_flight

st.set_page_config(page_title="Flight replay · CENG 480", page_icon="✈️", layout="wide")
ERRORS = (OSError, ValueError, LookupError, TypeError, ImportError, EOFError)


@st.cache_resource(show_spinner="Verifying model bundles…")
def load_service(root, selection, fallback):
    def load(bundle, backup=None):
        return InferenceService(root / bundle["manifest"], trusted_manifest_sha256=bundle["sha256"],
                                families=bundle.get("families"), fallback=backup)

    return load(selection, load(fallback) if fallback else None)


@st.cache_data(max_entries=32, ttl=300, show_spinner=False)
def search(store, *filters):
    return store.search(*filters)


@st.cache_data(max_entries=64, ttl=300, show_spinner=False)
def inputs(store, key, feature_set):
    return store.inputs(key, feature_set)


def select_flight(store, examples):
    st.subheader("Find a flight")
    modes = ["Flight ID", "Filters"]
    if examples:
        modes.insert(0, "Examples")
    mode = st.radio("Lookup method", modes, horizontal=True, label_visibility="collapsed")
    if mode == "Examples":
        return st.selectbox("Sample flights", examples)
    if mode == "Flight ID":
        return st.text_input("Stable flight ID", placeholder="Date|DOT|Number|From|To|HHMM").strip()

    with st.form("filters"):
        windows = store.study.splits
        day = st.date_input("Local service date", value=flight_date(examples[0]) if examples else
                            windows["validation"].start, min_value=windows["train"].start,
                            max_value=windows["validation"].end)
        left, right = st.columns(2)
        carrier = left.text_input("DOT carrier ID")
        number = right.text_input("Flight number")
        origin = left.text_input("Origin", max_chars=3)
        destination = right.text_input("Destination", max_chars=3)
        submitted = st.form_submit_button("Search flights", type="primary", width="stretch")
    if submitted:
        st.session_state.pop("matches", None)
        st.session_state.matches = search(store, day, carrier, number, origin, destination)
    if "matches" not in st.session_state:
        return None
    matches = st.session_state.matches
    if not matches:
        st.info("No flights found. Check the service date or remove a filter.")
        return None
    if len(matches) > RESULT_LIMIT:
        st.caption(f"First {RESULT_LIMIT} matches. Narrow the filters for more specific results.")
    return st.selectbox("Matching flights", matches[:RESULT_LIMIT])


def ticket(row):
    zone = ZoneInfo(row["origin_timezone"])
    dep, cutoff = row["scheduled_departure_utc"], row["cutoff_utc"]
    def clock(label, instant):
        local = instant.astimezone(zone)
        return (f'<div><small>{label}</small><strong>{local:%H:%M %Z}</strong>'
                f'<span>{local:%d %b} · {instant:%d %b %H:%M} UTC</span></div>')

    st.html(f"""
    <style>
    .flight-ticket {{display:flex; flex-wrap:wrap; align-items:center; gap:1.6rem; padding:1.6rem 2rem;
      border-radius:16px; background:linear-gradient(115deg,#0b203e,#12465a); color:#fff}}
    .flight-ticket small {{display:block; color:#8fe4d4; letter-spacing:.1em; font-weight:600;
      font-size:.73rem; text-transform:uppercase}}
    .flight-ticket strong {{display:block; font-size:1.55rem; margin:.28rem 0; color:white}}
    .flight-ticket span {{color:#d0e4ef; font-size:.86rem}}
    .flight-ticket .route {{flex:1 0 auto}}
    .flight-ticket .route strong {{font-size:2rem; letter-spacing:.04em}}
    .flight-ticket .route b {{color:#8fe4d4; font-weight:400}}
    </style>
    <div class="flight-ticket"><div class="route">
    <small>{row['service_date']:%d %b %Y} · Flight {row['flight_number']}</small>
    <strong>{escape(row['origin'])} <b>⟶</b> {escape(row['destination'])}</strong>
    <span>DOT carrier {row['carrier_dot_id']} · {escape(zone.key)}</span></div>
    {clock("Prediction cutoff", cutoff)}{clock("Scheduled departure", dep)}
    </div>""")
    st.caption(f"Flight ID  ·  `{row['flight_id']}`")


def probability(title, score, task, result, positive, negative):
    with st.container(border=True):
        st.metric(title, f"{score:.1%}")
        st.progress(score)
        threshold = result.thresholds[task]
        if threshold is None:
            st.write("No saved decision threshold")
        else:
            decision = positive if score >= threshold else negative
            st.write(f"**{decision}** · threshold {threshold:.1%}")
        st.caption("Sigmoid calibrated" if result.calibrated[task] else "Raw model probability")


def predictions(result):
    st.subheader("Disruption forecast")
    st.caption("Both delay estimates assume the flight operates.")
    first, second, third = st.columns(3)
    with first:
        probability("Cancellation risk", result.cancellation_probability, "cancellation", result,
                    "Cancel", "Operate")
    with second:
        probability("Delay ≥ 15 min if operated", result.delay_15_probability_if_operated, "delay_15",
                    result, "≥ 15 min", "< 15 min")
    with third.container(border=True):
        st.metric("Delay if operated", f"{result.delay_minutes_if_operated:.1f} min")
        st.write("Nonnegative departure delay")
        st.caption(f"Regression · {result.families['delay_minutes']}")
    st.caption("Cancellation is retrospective schedule-level risk. The dataset lacks cancellation announcement times.")


def details(row, weather, result, elapsed):
    if result.fallback_used:
        st.warning("Weather unavailable or too old. All three estimates use the schedule-only Set A models.")
    left, right = st.columns(2)
    with left.container(border=True):
        st.markdown("**Weather at cutoff**")
        for side in ("origin", "destination"):
            observation = weather.get(f"{side}_wx_obs_time_utc") if weather else None
            if observation:
                status = "Stale" if weather[f"{side}_wx_stale"] else "Available"
                status += f" · {observation:%d %b %Y %H:%M} UTC"
            else:
                status = "Not used" if result.missing_weather is None else "Missing"
            st.write(f"**{row[side]}** · {status}")
    with right.container(border=True):
        st.markdown("**Model provenance**")
        st.write(f"Set {result.feature_set} · {result.feature_path} · {elapsed:.0f} ms inference")
        st.caption(f"Run {result.run_id} · Version {result.model_version[:12]}")
        with st.expander("Model details"):
            st.code(result.model_version, language=None)
            st.json(result.families)


def local_explanation(service, schedule, weather, context):
    with st.expander("Local explanation"):
        if not st.checkbox("Calculate native TreeSHAP"):
            return
        tasks = {"Cancellation risk": "cancellation", "Delay ≥15 min if operated": "delay_15",
                 "Delay if operated (minutes)": "delay_minutes"}
        task = tasks[st.selectbox("Explain a prediction", list(tasks))]
        try:
            explanation = explain_flight(service, task, schedule, weather=weather, context=context)
        except (*ERRORS, RuntimeError) as exc:
            st.info(f"Explanation unavailable. {exc}")
            return
        st.caption(f"Set {explanation.feature_set} · {explanation.family} · {explanation.scale}")
        st.write(f"Base {explanation.expected[0]:.3g} → model output {explanation.raw_output[0]:.3g}")
        rows = sorted(zip(explanation.features.columns, explanation.features.iloc[0],
                          explanation.contributions[0]), key=lambda row: abs(row[2]), reverse=True)
        st.dataframe([{"Feature": name, "Encoded value": str(value), "SHAP": float(contribution)}
                      for name, value, contribution in rows[:12]], hide_index=True)
        st.caption("Top 12 contributions by magnitude. Classifier log-odds precede calibration. "
                   "Regression minutes precede clipping. SHAP describes model behavior and cannot establish causation.")



def main():
    st.title("Historical flight replay")
    st.caption("CENG 480  /  U.S. domestic flights  /  60 minutes before departure")
    location = os.environ.get("FLIGHT_REPLAY_CONFIG")
    if not location:
        st.info("Set FLIGHT_REPLAY_CONFIG to a trusted replay JSON file. See docs/REPLAY.md for setup.")
        return
    path = Path(location).expanduser().resolve()
    config = json.loads(path.read_text(encoding="utf-8"))
    root = path.parent
    study = load_study_config(DEFAULT_CONFIG)
    store = ReplayStore(study, root / config["features"], **{
        name: root / config[name] for name in ("weather", "set_c", "labels") if config.get(name)})
    if config.get("synthetic"):
        st.info("Synthetic demonstration · These flights and estimates illustrate the workflow only.")
    with st.sidebar:
        st.caption("✈  FLIGHT REPLAY   /   CENG 480")
        key = select_flight(store, config.get("examples", []))
        st.divider()
        st.caption("Academic prototype · Historical data only. Do not use for operational or travel decisions.")
    if not key:
        st.info("Select a flight in the sidebar to replay its forecast.")
        return
    flight_date(key)
    service = load_service(root, config["primary"], config.get("fallback"))
    schedule, weather, context = inputs(store, key, service.feature_set)
    start = perf_counter()
    result = service.predict(schedule, weather=weather, context=context)
    elapsed = (perf_counter() - start) * 1000
    ticket(schedule)
    predictions(result)
    details(schedule, weather, result, elapsed)
    local_explanation(service, schedule, weather, context)
    if store.labels and st.toggle("Reveal recorded outcome", key=f"outcome-{key}"):
        st.info(outcome_text(store.outcome(key)))


try:
    main()
except ERRORS as error:
    st.error(f"Replay unavailable. {error}")
    st.caption("Check the flight ID, development partitions and trusted artifact configuration in docs/REPLAY.md.")
