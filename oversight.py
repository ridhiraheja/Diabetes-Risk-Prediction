"""Human oversight (reviews, audit trail, feedback analytics) and threshold simulator."""
import sqlite3
from contextlib import closing
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

STATUSES = ["Pending Review", "Reviewed", "Requires Further Assessment"]
ASSESSMENTS = ["Agrees with model", "Disagrees with model", "Unable to determine"]
COLORS = ["#789B91", "#C79FA5", "#C59B70", "#8E9FB8"]

SCHEMA = """
CREATE TABLE IF NOT EXISTS prediction_reviews (
    prediction_id INTEGER PRIMARY KEY REFERENCES predictions(prediction_id),
    status TEXT NOT NULL, assessment TEXT, flagged TEXT, reviewer TEXT, notes TEXT,
    reviewed_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS audit_log (
    event_id INTEGER PRIMARY KEY AUTOINCREMENT, prediction_id INTEGER NOT NULL,
    event_type TEXT NOT NULL, event_at TEXT NOT NULL, details TEXT);
CREATE INDEX IF NOT EXISTS idx_audit_prediction ON audit_log(prediction_id);
CREATE TRIGGER IF NOT EXISTS log_prediction AFTER INSERT ON predictions BEGIN
    INSERT INTO audit_log(prediction_id, event_type, event_at, details)
    VALUES (NEW.prediction_id, 'Prediction created', NEW.predicted_at, NEW.predicted_class); END;
CREATE TRIGGER IF NOT EXISTS log_delete AFTER DELETE ON predictions BEGIN
    DELETE FROM prediction_reviews WHERE prediction_id = OLD.prediction_id;
    INSERT INTO audit_log(prediction_id, event_type, event_at, details)
    VALUES (OLD.prediction_id, 'Prediction deleted', datetime('now','localtime'), ''); END;
CREATE TRIGGER IF NOT EXISTS log_review AFTER INSERT ON prediction_reviews BEGIN
    INSERT INTO audit_log(prediction_id, event_type, event_at, details)
    VALUES (NEW.prediction_id, 'Review created', NEW.reviewed_at,
            NEW.status || ' | ' || COALESCE(NEW.assessment, 'No assessment')); END;
CREATE TRIGGER IF NOT EXISTS log_update AFTER UPDATE ON prediction_reviews BEGIN
    INSERT INTO audit_log(prediction_id, event_type, event_at, details)
    VALUES (NEW.prediction_id, 'Review updated', NEW.reviewed_at,
            OLD.status || ' -> ' || NEW.status || ' | ' || COALESCE(NEW.assessment, 'No assessment')); END;
INSERT INTO audit_log(prediction_id, event_type, event_at, details)
    SELECT prediction_id, 'Prediction created', predicted_at, predicted_class FROM predictions p
    WHERE NOT EXISTS (SELECT 1 FROM audit_log a WHERE a.prediction_id = p.prediction_id);
"""


def init_db(connect):
    """Adds new tables and triggers only; existing prediction rows are never altered."""
    with closing(connect()) as conn:
        conn.executescript(SCHEMA)


def query(app, sql, params=()):
    with closing(app.history_connection()) as conn:
        return pd.read_sql_query(sql, conn, params=params)


def save_review(app, pid, status, assessment, flagged, reviewer, notes):
    values = (status, assessment, "; ".join(flagged), reviewer.strip(), notes.strip())
    with closing(app.history_connection()) as conn, conn:
        old = conn.execute("SELECT status, assessment, flagged, reviewer, notes FROM prediction_reviews "
                           "WHERE prediction_id=?", (pid,)).fetchone()
        if old == values:
            return False
        conn.execute("""INSERT INTO prediction_reviews
            (prediction_id, status, assessment, flagged, reviewer, notes, reviewed_at)
            VALUES (?,?,?,?,?,?,?) ON CONFLICT(prediction_id) DO UPDATE SET
            status=excluded.status, assessment=excluded.assessment, flagged=excluded.flagged,
            reviewer=excluded.reviewer, notes=excluded.notes, reviewed_at=excluded.reviewed_at""",
                     (pid, *values, datetime.now().strftime("%Y-%m-%d %H:%M:%S")))
    return True


def factors(app, row):
    """Logistic Regression contribution = coefficient x transformed value."""
    classifier, preprocessor = app.get_classifier_parts()
    if classifier is None or preprocessor is None or not hasattr(classifier, "coef_"):
        return None
    cols = ["pregnancies", "glucose", "blood_pressure", "skin_thickness", "insulin", "bmi", "pedigree", "age"]
    profile = app.get_profile_from_values({n: row[c] for n, c in zip(app.required_original, cols)})
    x = preprocessor.transform(app.build_model_input(profile))
    x = x.toarray() if hasattr(x, "toarray") else np.asarray(x)
    out = pd.DataFrame({"Factor": [n.split("__")[-1] for n in preprocessor.get_feature_names_out()],
                        "Contribution": x[0] * classifier.coef_[0]})
    return out.reindex(out["Contribution"].abs().sort_values(ascending=False).index).head(6)


def review_center(app):
    app.hero("HUMAN IN THE LOOP", "Human Oversight & Review Center",
             "Reviewer assessments are stored separately and never change the model's prediction.")
    data = query(app, """SELECT p.*, COALESCE(r.status,'Pending Review') AS status, r.assessment,
        r.flagged, r.reviewer, r.notes, r.reviewed_at FROM predictions p
        LEFT JOIN prediction_reviews r USING (prediction_id)""")
    queue, analytics, audit = st.tabs(["Review queue", "Feedback analytics", "Audit trail"])
    with queue:
        review_queue(app, data)
    with analytics:
        feedback(app, data)
    with audit:
        log = query(app, "SELECT prediction_id AS 'Prediction', event_type AS 'Event', "
                         "event_at AS 'Time', details AS 'Details' FROM audit_log ORDER BY event_id DESC")
        app.show_table(log, 420)


def review_queue(app, data):
    if data.empty:
        st.info("No predictions to review yet.")
        return
    a, b, c = st.columns(3)
    search = a.text_input("Prediction ID", placeholder="DG-000001", key="rv_search").strip()
    status = b.multiselect("Review status", STATUSES, placeholder="All", key="rv_status")
    risk = c.multiselect("Risk category", ["Low", "Moderate", "High"], placeholder="All", key="rv_risk")
    d, e = st.columns(2)
    dates = pd.to_datetime(data["predicted_at"]).dt.date
    period = d.date_input("Date range", value=(dates.min(), dates.max()), key="rv_dates")
    newest = e.selectbox("Sort", ["Newest first", "Oldest first"], key="rv_sort") == "Newest first"
    data = data.assign(ID=data["prediction_id"].map(lambda i: f"DG-{i:06d}"))
    mask = data["ID"].str.contains(search, case=False, regex=False)
    if status:
        mask &= data["status"].isin(status)
    if risk:
        mask &= data["risk_category"].isin(risk)
    if len(period) == 2:
        mask &= dates.between(*period)
    shown = data[mask].sort_values("prediction_id", ascending=not newest)
    if shown.empty:
        st.info("No predictions match these filters.")
        return
    app.show_table(shown[["ID", "predicted_at", "predicted_class", "probability", "risk_category", "status"]]
                   .set_axis(["ID", "Time", "Model prediction", "Probability", "Risk", "Status"], axis=1), 250)

    chosen = st.selectbox("Open a record", shown["ID"].tolist(), key="rv_open")
    row = shown[shown["ID"] == chosen].iloc[0]
    pid = int(row["prediction_id"])
    m1, m2, m3 = st.columns(3)
    m1.metric("Model prediction", row["predicted_class"])
    m2.metric("Predicted probability", f"{row['probability']:.1%}")
    m3.metric("Risk category", row["risk_category"])
    app.show_table(row[["pregnancies", "glucose", "blood_pressure", "skin_thickness", "insulin",
                        "bmi", "pedigree", "age", "threshold"]].to_frame().T.astype(float), 80)
    top = factors(app, row)
    names = list(app.required_original)
    if top is not None:
        st.markdown("**Key contributing factors** (current model; positive values raise the score)")
        app.show_table(top, 250)

    saved = [None if pd.isna(row[k]) else row[k] for k in ["assessment", "flagged", "reviewer", "notes"]]
    with st.form(f"review_{pid}"):
        new_status = st.selectbox("Review status", STATUSES,
                                  index=1 if row["status"] == STATUSES[0] else STATUSES.index(row["status"]))
        assessment = st.radio("Human assessment", ASSESSMENTS, horizontal=True,
                              index=ASSESSMENTS.index(saved[0]) if saved[0] else None)
        flagged = st.multiselect("Risk factors you want to flag", names,
                                 default=[x for x in (saved[1] or "").split("; ") if x in names])
        reviewer = st.text_input("Reviewer name or identifier (optional)", value=saved[2] or "")
        notes = st.text_area("Reviewer notes", value=saved[3] or "")
        if st.form_submit_button("Save review"):
            if new_status == "Reviewed" and not assessment:
                st.error("Choose an assessment before marking this as reviewed.")
            elif save_review(app, pid, new_status, assessment, flagged, reviewer, notes):
                st.session_state["rv_saved"] = chosen
                st.rerun()
            else:
                st.info("Nothing changed.")
    if st.session_state.pop("rv_saved", None):
        st.success("Review saved.")
    st.markdown("**Timeline**")
    events = query(app, "SELECT event_at AS Time, event_type AS Event, details AS Details "
                        "FROM audit_log WHERE prediction_id=? ORDER BY event_id", (pid,))
    fig = px.scatter(events, x="Time", y="Event", color="Event", hover_data=["Details"], color_discrete_sequence=COLORS)
    fig.update_traces(marker=dict(size=14))
    fig.update_xaxes(type="category")
    st.plotly_chart(app.chart_style(fig, 300), use_container_width=True, theme=None)
    app.show_table(events, 180)


def feedback(app, data):
    total = len(data)
    done = data[data["status"] == "Reviewed"]
    a, b, c, d, e = st.columns(5)
    a.metric("Reviewed", len(done))
    b.metric("Pending", int((data["status"] == "Pending Review").sum()))
    c.metric("Completion", f"{len(done) / total:.0%}" if total else "N/A")
    d.metric("Agreement", f"{(done['assessment'] == ASSESSMENTS[0]).mean():.0%}" if len(done) else "N/A")
    e.metric("Disagreement", f"{(done['assessment'] == ASSESSMENTS[1]).mean():.0%}" if len(done) else "N/A")
    st.caption("Agreement figures are reviewer feedback on reviewed records. They are not model accuracy.")
    if done.empty:
        st.info("Charts appear once a record is marked Reviewed.")
        return

    def bar(frame, x, title):
        fig = px.bar(frame, x=x, y="count", title=title, color_discrete_sequence=COLORS)
        st.plotly_chart(app.chart_style(fig, 340), use_container_width=True, theme=None)

    bar(done["assessment"].value_counts().reset_index(), "assessment", "Assessment outcomes")
    flags = data["flagged"].dropna().str.split("; ").explode()
    flags = flags[flags != ""]
    if len(flags):
        bar(flags.value_counts().rename_axis("factor").reset_index(), "factor", "Factors flagged by reviewers")
    activity = query(app, "SELECT substr(event_at,1,10) AS day, COUNT(*) AS count FROM audit_log "
                          "WHERE event_type LIKE 'Review%' GROUP BY day ORDER BY day")
    bar(activity, "day", "Review activity")


def threshold_simulator(app):
    app.hero("WHAT THE CUT-OFF CHANGES", "Threshold Simulator",
             "Uses the saved held-out test predictions. The model and prediction page are not changed.")
    test = app.prediction_df
    needed = {"Actual_Outcome", "Diabetes_Risk_Probability"}
    if test is None or not needed <= set(test.columns):
        st.warning("results/diabetes_predictions.csv with actual outcomes and probabilities is required.")
        return
    t = st.slider("Threshold", 0.05, 0.95, 0.50, 0.01, key="sim_threshold")
    y = test["Actual_Outcome"].to_numpy() == 1
    p = test["Diabetes_Risk_Probability"].to_numpy() >= t
    tp, tn = int((y & p).sum()), int((~y & ~p).sum())
    fp, fn = int((~y & p).sum()), int((y & ~p).sum())
    ratio = lambda n, d: f"{n / d:.1%}" if d else "N/A"
    cols = st.columns(5)
    for col, (name, value) in zip(cols, [
            ("Accuracy", ratio(tp + tn, len(y))), ("Precision", ratio(tp, tp + fp)),
            ("Recall", ratio(tp, tp + fn)), ("Specificity", ratio(tn, tn + fp)),
            ("F1 score", ratio(2 * tp, 2 * tp + fp + fn))]):
        col.metric(name, value)
    a, b = st.columns(2)
    a.metric("False positives", fp)
    b.metric("False negatives", fn)
    fig = px.imshow([[tn, fp], [fn, tp]], text_auto=True, x=["Predicted 0", "Predicted 1"],
                    y=["Actual 0", "Actual 1"], title=f"Confusion matrix ({len(y)} test records)",
                    color_continuous_scale=["#F6F0E6", "#A9B9A5", "#789B91"])
    st.plotly_chart(app.chart_style(fig, 400), use_container_width=True, theme=None)
