"""Run with streamlit run app/streamlit_app.py from the repository root."""

import json
import os
from html import escape
from numbers import Real
from pathlib import Path
from time import perf_counter
from zoneinfo import ZoneInfo

import pandas as pd
import streamlit as st

from flight_delay_prediction.__main__ import DEFAULT_CONFIG
from flight_delay_prediction.data.replay import RESULT_LIMIT, ReplayStore, flight_date, outcome_text
from flight_delay_prediction.data.study import load_study_config
from flight_delay_prediction.models.inference import InferenceService
from flight_delay_prediction.models.previous_leg import PreviousLegService
from flight_delay_prediction.data.full_history import SET_D_INPUTS
from flight_delay_prediction.models.explain import explain_flight

st.set_page_config(page_title="Flight replay · CENG 480", page_icon="✈️", layout="wide")
ERRORS = (OSError, ValueError, LookupError, TypeError, ImportError, EOFError, RuntimeError)


@st.cache_resource(show_spinner="Verifying model bundles…")
def load_service(root, selection, fallback, delay=None):
    def load(bundle, backup=None):
        return InferenceService(root / bundle["manifest"], trusted_manifest_sha256=bundle["sha256"],
                                families=bundle.get("families"), fallback=backup)

    base = load(selection, load(fallback) if fallback else None)
    if delay:
        return PreviousLegService(base, root / delay["manifest"], trusted_manifest_sha256=delay["sha256"])
    return base


@st.cache_data(max_entries=32, ttl=300, show_spinner=False)
def search(store, *filters):
    return store.search(*filters)


@st.cache_data(max_entries=64, ttl=300, show_spinner=False)
def inputs(store, key, feature_set):
    return *store.inputs(key, feature_set), store.prior_leg(key)


@st.cache_data(max_entries=128, ttl=300, show_spinner="Calculating native TreeSHAP…")
def cached_explanation(_service, model_identity, task, schedule, weather, context, prior):
    # Identity includes both bundles and their selected task models. Inputs are
    # hashed too, so changed observations or cutoffs cannot reuse a result.
    return explain_flight(_service, task, schedule, weather=weather, context=context, prior=prior)


def explanation_identity(service):
    base = getattr(service, "base", service)
    return tuple((bundle.version, tuple((task, model.model_version)
                                        for task, model in bundle.models.items()))
                 for bundle in (service, base, base.fallback) if bundle is not None)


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
                    "Above cancellation threshold", "Below cancellation threshold")
    with second:
        probability("Delay ≥ 15 min if operated", result.delay_15_probability_if_operated, "delay_15",
                    result, "≥ 15 min", "< 15 min")
    with third.container(border=True):
        st.metric("Delay if operated", f"{result.delay_minutes_if_operated:.1f} min")
        st.write("Nonnegative departure delay")
        st.caption(f"Regression · {result.families['delay_minutes']}")
    st.caption("Cancellation probability estimates retrospective schedule-level risk. "
               "Cancellation announcement times are unavailable, so the model cannot tell "
               "whether cancellation was already known at cutoff.")


def details(row, weather, result, elapsed):
    if result.fallback_used:
        st.warning("Weather unavailable or too old. All three estimates use the schedule-only Set A models.")
    elif result.stale_weather:
        st.warning("A weather observation is stale but within the allowed age. The selected weather model is still used.")
    left, right = st.columns(2)
    with left.container(border=True):
        st.markdown("**Weather at cutoff**")
        for side in ("origin", "destination"):
            observation = weather.get(f"{side}_wx_obs_time_utc") if weather else None
            if observation:
                status = "Stale observation" if weather[f"{side}_wx_stale"] else "Recorded observation"
                status += f" · {observation:%d %b %Y %H:%M} UTC"
                age = weather.get(f"{side}_wx_age_minutes")
                if age is not None:
                    status += f" · {age:g} min old"
                if result.fallback_used:
                    status += " · excluded from prediction"
            else:
                status = "Not used" if result.missing_weather is None else "Missing"
            st.write(f"**{row[side]}** · {status}")
    with right.container(border=True):
        st.markdown("**Model provenance**")
        st.write(f"{elapsed:.0f} ms inference · " + " / ".join(dict.fromkeys(result.task_paths.values())))
        for task, label in (("cancellation", "Cancellation"), ("delay_15", "Delay ≥15 min"),
                            ("delay_minutes", "Minutes")):
            st.caption(f"{label} · {result.task_paths[task]} · {result.families[task]} · "
                       f"{result.task_runs[task]} · {result.task_versions[task][:12]}")
        with st.expander("Model details"):
            st.code(result.model_version, language=None)
            st.json(result.task_versions)


FEATURE_LABELS = {
    "carrier_dot_id": "Carrier (DOT ID)",
    "origin": "Origin airport",
    "destination": "Destination airport",
    "minute_of_day": "Departure minute of day",
    "scheduled_elapsed_minutes": "Scheduled flight duration (min)",
    "prior_turn_minutes": "Scheduled turnaround (min)",
    "prior_dep_delay": "Previous departure delay (min)",
    "prior_arr_delay": "Previous arrival delay (min)",
    "prior_overdue_minutes": "Overdue at cutoff (min)",
    "distance_miles": "Distance (miles)",
}


def contribution_rows(explanation):
    rows = []
    for name, value, contribution in zip(explanation.features.columns,
                                         explanation.features.iloc[0], explanation.contributions[0]):
        label = FEATURE_LABELS.get(name, name.replace("_wx_", "_weather_").replace("_", " ").capitalize())
        if pd.isna(value):
            shown = "Missing / unseen"
        elif isinstance(value, Real):
            shown = f"{value:.5g}"
        else:
            shown = str(value)
        rows.append({"Feature": label, "Encoded value": shown, "Contribution": float(contribution),
                     "Model field": name})
    positive = sorted((row for row in rows if row["Contribution"] > 0),
                      key=lambda row: row["Contribution"], reverse=True)[:6]
    negative = sorted((row for row in rows if row["Contribution"] < 0),
                      key=lambda row: row["Contribution"])[:6]
    return positive, negative


def local_explanation(service, schedule, weather, context, prior):
    with st.expander("Local explanation"):
        if not st.checkbox("Calculate native TreeSHAP", key="enable_shap"):
            return
        tasks = {"Cancellation risk": "cancellation", "Delay ≥15 min if operated": "delay_15",
                 "Delay if operated (minutes)": "delay_minutes"}
        label = st.selectbox("Explain a prediction", list(tasks), key="explanation_task")
        task = tasks[label]
        try:
            explanation = cached_explanation(service, explanation_identity(service), task,
                                             schedule, weather, context, prior)
        except ERRORS as exc:
            st.info(f"Explanation unavailable. {exc}")
            return
        st.markdown(f"**{label}**")
        path = " · schedule-only fallback" if explanation.fallback_used else ""
        st.caption(f"Set {explanation.feature_set} · {explanation.family} · {explanation.scale}{path}")
        st.caption(f"Run {explanation.run_id} · Task model version {explanation.model_version}")
        st.write(f"Raw model output ({explanation.scale}): base {explanation.expected[0]:.3g} "
                 f"→ {explanation.raw_output[0]:.3g}")
        if task == "delay_minutes":
            st.write(f"Displayed prediction after nonnegative clipping: {explanation.prediction[0]:.1f} min")
        else:
            policy = "sigmoid calibrated" if explanation.calibrated else "raw probability"
            st.write(f"Displayed probability ({policy}): {explanation.prediction[0]:.1%}")
            st.caption("Contributions are in log-odds before probability conversion and any calibration.")
        st.caption("Positive values increase the raw model output. Negative values decrease it.")
        positive, negative = contribution_rows(explanation)
        left, right = st.columns(2)
        for column, heading, rows in ((left, "Strongest positive contributions", positive),
                                      (right, "Strongest negative contributions", negative)):
            with column:
                st.markdown(f"**{heading}**")
                if rows:
                    st.dataframe(rows, hide_index=True,
                                 column_order=["Contribution", "Feature", "Encoded value"],
                                 column_config={
                                     "Contribution": st.column_config.NumberColumn(format="%+.4f", width="small"),
                                     "Feature": st.column_config.TextColumn(width="medium"),
                                     "Encoded value": st.column_config.TextColumn(width="small"),
                                     "Model field": None,
                                 })
                else:
                    st.caption("No contributions of this sign.")
        st.caption("Up to six features per direction. SHAP describes model behavior and cannot establish causation.")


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
        name: root / config[name] for name in ("weather", "set_c", "labels", "set_d") if config.get(name)})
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
    if config.get("delay") and not store.set_d:
        raise ValueError("Configure the Set D feature directory with the delay bundle.")
    service = load_service(root, config["primary"], config.get("fallback"), config.get("delay"))
    schedule, weather, context, prior = inputs(store, key, getattr(service, "base", service).feature_set)
    start = perf_counter()
    options = {"prior": prior} if config.get("delay") else {}
    result = service.predict(schedule, weather=weather, context=context, **options)
    elapsed = (perf_counter() - start) * 1000
    ticket(schedule)
    predictions(result)
    details(schedule, weather, result, elapsed)
    if config.get("delay"):
        linked = prior is not None and prior["prior_link"] == 1
        st.write("**Previous aircraft leg** · " + ("Linked" if linked else "No eligible link"))
        st.caption("BTS identifies the aircraft that actually flew. The aircraft assigned at cutoff may differ.")
        if linked:
            with st.expander("Previous leg at cutoff · minutes"):
                for field in SET_D_INPUTS:
                    value = prior.get(field)
                    shown = "Unavailable" if pd.isna(value) else f"{value:g}"
                    st.write(f"{FEATURE_LABELS[field]} · {shown}")
    local_explanation(service, schedule, weather, context, prior)
    if store.labels and st.toggle("Reveal recorded outcome", key=f"outcome-{key}"):
        st.info(outcome_text(store.outcome(key)))


try:
    main()
except ERRORS as error:
    st.error(f"Replay unavailable. {error}")
    st.caption("Check the flight ID, development partitions and trusted artifact configuration in docs/REPLAY.md.")
