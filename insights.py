"""Explainability, governance, alerts, record tools, reports and batch review."""
import hashlib, io, itertools, os, textwrap, uuid
from contextlib import closing
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from sklearn.model_selection import train_test_split

import oversight

DB_COLS = ["pregnancies", "glucose", "blood_pressure", "skin_thickness", "insulin", "bmi", "pedigree", "age"]
COLORS = ["#789B91", "#C79FA5", "#C59B70", "#8E9FB8"]
CHANGEABLE = {"Glucose": 70, "BMI": 18.5, "BloodPressure": 60}  # lowest value ever proposed


def now():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def chart(app, fig, h=380):
    st.plotly_chart(app.chart_style(fig, h), use_container_width=True, theme=None)


def init_db(app):
    with open(app.MODEL_PATH, "rb") if app.model is not None else io.BytesIO() as f:
        digest = hashlib.sha256(f.read()).hexdigest()[:12]
    with closing(app.history_connection()) as conn:
        conn.execute("PRAGMA user_version = 2")  # schema version of the oversight tables
        conn.executescript("""
        CREATE TABLE IF NOT EXISTS model_versions (version_id TEXT PRIMARY KEY, name TEXT, path TEXT,
            first_seen TEXT, training_data TEXT, notes TEXT, active INTEGER);
        CREATE TABLE IF NOT EXISTS prediction_versions (prediction_id INTEGER PRIMARY KEY, version_id TEXT);
        CREATE TRIGGER IF NOT EXISTS tag_model AFTER INSERT ON predictions BEGIN
            INSERT OR IGNORE INTO prediction_versions
            SELECT NEW.prediction_id, version_id FROM model_versions WHERE active=1; END;""")
        with conn:
            conn.execute("INSERT OR IGNORE INTO model_versions (version_id, name, path, first_seen, training_data, notes, active) "
                         "VALUES (?,?,?,?,?,?,0)",
                         (digest, type(app.get_classifier_parts()[0]).__name__, os.path.relpath(app.MODEL_PATH, app.PROJECT_PATH),
                          now(), os.path.basename(app.DATA_PATH), ""))
            conn.execute("UPDATE model_versions SET active = (version_id = ?)", (digest,))
            if "metrics" not in [c[1] for c in conn.execute("PRAGMA table_info(model_versions)")]:
                conn.execute("ALTER TABLE model_versions ADD COLUMN metrics TEXT")
            if getattr(app, "metrics_df", None) is not None:
                conn.execute("UPDATE model_versions SET metrics=? WHERE version_id=? AND metrics IS NULL",
                             (app.metrics_df.to_csv(index=False), digest))


def records(app):
    d = oversight.query(app, """SELECT p.*, COALESCE(r.status,'Pending Review') status, r.assessment,
        r.reviewer, r.notes, r.reviewed_at, v.version_id FROM predictions p
        LEFT JOIN prediction_reviews r USING(prediction_id)
        LEFT JOIN prediction_versions v USING(prediction_id) ORDER BY p.prediction_id DESC""")
    d.index = [f"DG-{i:06d}" for i in d["prediction_id"]]
    return d


def profile(app, row):
    return pd.DataFrame([[float(row[c]) for c in DB_COLS]], columns=app.required_original)


def alerts(app, values, probability=None, threshold=0.5):
    """(level, message) pairs. Values are only checked, never changed."""
    out = []
    for name in app.required_original:
        v, ref = values[name], app.df[name].dropna()
        if pd.isna(v):
            out.append(("Warning", f"{name} is missing."))
        elif v < ref.min() or v > ref.max():
            out.append(("Warning", f"{name} = {v:g} is outside the training range {ref.min():g} to {ref.max():g}."))
        elif v < ref.quantile(.01) or v > ref.quantile(.99):
            out.append(("Note", f"{name} = {v:g} is unusual for the training data."))
    if probability is not None:
        if probability >= .6:
            out.append(("Attention", "High model score. This is not a diagnosis."))
        if abs(probability - threshold) <= .10:
            out.append(("Note", "The score is within 10 points of the threshold, so small changes may flip the class."))
    return out


def show_alerts(items):
    for level, message in items:
        {"Warning": st.warning, "Attention": st.error}.get(level, st.info)(f"{level}: {message}")


def counterfactual(app, original, threshold):
    """Smallest standardised change (one or two features) that flips the class."""
    base = app.predict_profile(original, threshold)[1]
    grids = {n: np.linspace(max(low, app.df[n].quantile(.05)), app.df[n].quantile(.95), 25).round(1)
             for n, low in CHANGEABLE.items()}
    trials = []
    for size in (1, 2):
        for names in itertools.combinations(grids, size):
            for vals in itertools.product(*(grids[n] for n in names)):
                trial = original.iloc[0].to_dict()
                trial.update(zip(names, vals))
                cost = sum(abs(trial[n] - original.iloc[0][n]) / app.df[n].std() for n in names)
                trials.append({**trial, "_cost": cost})
    t = pd.DataFrame(trials)
    p = app.model.predict_proba(app.build_model_input(t[app.required_original]))[:, list(app.model.classes_).index(1)]
    ok = t.assign(_p=p)[(p >= threshold) != bool(base)]
    return None if ok.empty else ok.loc[ok["_cost"].idxmin()]


def intelligence(app):
    app.hero("MODEL BEHAVIOUR", "AI Intelligence & Explainability", "Mathematical model scenarios, not medical advice or causal effects.")
    a, b, c = st.tabs(["Counterfactual", "Uncertainty monitor", "Interaction explorer"])
    d = records(app)
    with a:
        if d.empty or app.model is None:
            st.info("A saved prediction and the model are needed.")
        else:
            row = d.loc[st.selectbox("Prediction", d.index, key="cf_id")]
            x = profile(app, row)
            found = counterfactual(app, x, row["threshold"])
            if found is None:
                st.info("No valid counterfactual was found within the allowed ranges (Glucose, BMI, Blood pressure).")
            else:
                t = pd.DataFrame({"Feature": app.required_original, "Original": x.iloc[0].values,
                                  "Alternative": [found[n] for n in app.required_original]})
                t["Changed"] = np.where(np.isclose(t["Original"], t["Alternative"]), "No", "Yes")
                app.show_table(t, 320)
                m, n = st.columns(2)
                m.metric("Original probability", f"{app.predict_profile(x)[0]:.1%}")
                n.metric("Alternative probability", f"{found['_p']:.1%}")
                st.caption("This shows how the model responds. It does not mean any change would prevent or reverse diabetes.")
    with b:
        if d.empty:
            st.info("No predictions yet.")
        else:
            u = d[["probability", "threshold", "predicted_class"]].copy()
            u["distance"] = (u["probability"] - u["threshold"]).abs()
            u["reading"] = np.where(u["distance"] <= .10, "Close to threshold", "Further from threshold")
            app.show_table(u.rename_axis("ID").reset_index(), 320)
            st.caption("Probability calibration has not been evaluated, so this is not calibrated confidence or clinical certainty.")
    with c:
        names = app.required_original
        st.info("The scatter shows association in the data. The heatmap shows what this model does when two inputs change. "
                "Neither shows that a factor causes diabetes.")
        x = st.selectbox("Horizontal", names, index=1, key="ix")
        y = st.selectbox("Vertical", names, index=5, key="iy")
        ages = st.slider("Age filter", 21, 81, (21, 81), key="iage")
        data = app.df[app.df["Age"].between(*ages)]
        if x == y or app.model is None:
            st.info("Choose two different features.")
            return
        chart(app, px.scatter(data, x=x, y=y, color="Outcome_Label", color_discrete_sequence=COLORS,
                              title="Observed association"))
        gx, gy = (np.linspace(app.df[n].quantile(.05), app.df[n].quantile(.95), 30) for n in (x, y))
        grid = pd.DataFrame([app.df[names].median().to_dict()] * 900)
        grid[x], grid[y] = np.tile(gx, 30), np.repeat(gy, 30)
        p = app.model.predict_proba(app.build_model_input(grid))[:, list(app.model.classes_).index(1)]
        chart(app, px.imshow(p.reshape(30, 30), x=gx.round(2), y=gy.round(2), origin="lower", aspect="auto",
                             color_continuous_scale=["#F6F0E6", "#C79FA5"], labels=dict(x=x, y=y, color="Probability"),
                             title="Model score, other features held at their medians"), 440)


def psi(expected, actual):
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, 11)))[1:-1]
    e, a = (np.bincount(np.searchsorted(edges, v), minlength=len(edges) + 1) / len(v) for v in (expected, actual))
    e, a = np.clip(e, 1e-4, None), np.clip(a, 1e-4, None)
    return float(((a - e) * np.log(a / e)).sum())


def drift_table(app, d):
    rows = []
    for name, col in zip(app.required_original, DB_COLS):
        ref, new = app.df[name].dropna(), d[col].dropna()
        score = psi(ref, new)
        rows.append([name, round(score, 3), "Low" if score < .1 else "Moderate" if score < .25 else "Significant",
                     ref.mean(), new.mean(), ref.std(), new.std()])
    return pd.DataFrame(rows, columns=["Feature", "PSI", "Severity", "Data mean", "New mean", "Data SD", "New SD"])


def governance(app):
    app.hero("MONITORING", "Model Governance & Monitoring", "Input drift, subgroup results and model versions.")
    a, b, c = st.tabs(["Drift", "Subgroups", "Model versions"])
    d = records(app)
    with a:
        if len(d) < 30:
            st.info(f"Drift needs at least 30 saved predictions; there are {len(d)}.")
        else:
            table = drift_table(app, d)
            app.show_table(table, 320)
            name = st.selectbox("Compare distribution", app.required_original, key="drift_f")
            both = pd.concat([pd.DataFrame({"Value": app.df[name], "Source": "Dataset"}),
                              pd.DataFrame({"Value": d[DB_COLS[app.required_original.index(name)]], "Source": "Predictions"})])
            chart(app, px.histogram(both, x="Value", color="Source", histnorm="percent", barmode="overlay",
                                    opacity=.7, color_discrete_sequence=COLORS))
        st.caption("Drift does not prove performance has worsened; that needs real outcomes.")
    with b:
        _, test = train_test_split(app.df, test_size=.2, random_state=42, stratify=app.df["Outcome"])
        p = app.model.predict_proba(app.build_model_input(test[app.required_original]))[:, list(app.model.classes_).index(1)]
        saved = app.prediction_df
        if saved is None or len(saved) != len(test) or not np.allclose(p, saved["Diabetes_Risk_Probability"], atol=.001):
            st.warning("The rebuilt test split does not match the saved test predictions, so subgroup results are withheld.")
        else:
            basis = st.selectbox("Subgroup", ["Age", "Pregnancies", "BMI"], key="sg_basis")
            bins = {"Age": ([0, 30, 45, 200], ["21-30", "31-45", "46+"]),
                    "Pregnancies": ([-1, 1, 4, 99], ["0-1", "2-4", "5+"]),
                    "BMI": ([0, 25, 30, 99], ["Under 25", "25-30", "Over 30"])}[basis]
            groups = pd.cut(test[basis], bins[0], labels=bins[1])
            rows = []
            for g in groups.cat.categories:
                m = (groups == g).to_numpy()
                y, q = test["Outcome"].to_numpy()[m] == 1, p[m] >= .5
                tp, fp, fn, tn = (y & q).sum(), (~y & q).sum(), (y & ~q).sum(), (~y & ~q).sum()
                div = lambda n, k: n / k if k else np.nan
                rows.append([g, m.sum(), div(tp + tn, m.sum()), div(tp, tp + fp), div(tp, tp + fn),
                             div(2 * tp, 2 * tp + fp + fn), div(fn, fn + tp), div(fp, fp + tn),
                             "Too small" if min(y.sum(), (~y).sum()) < 20 else "OK"])
            app.show_table(pd.DataFrame(rows, columns=[basis, "N", "Accuracy", "Precision", "Recall", "F1",
                                                       "False-negative rate", "False-positive rate", "Sample"]), 180)
            st.caption("Held-out rows at threshold 0.50. Small groups are flagged. This cannot establish clinical or demographic fairness.")
    with c:
        v = oversight.query(app, "SELECT * FROM model_versions")
        app.show_table(v, 140)
        if app.metrics_df is not None:
            st.markdown("**Saved evaluation metrics (current results file)**")
            app.show_table(app.metrics_df, 140)
        st.caption("First seen is when the app first recorded the file, not its training date, which is not stored.")
        active = v[v["active"] == 1].iloc[0]
        note = st.text_area("Model selection notes", active["notes"] or "")
        if st.button("Save notes"):
            with closing(app.history_connection()) as conn, conn:
                conn.execute("UPDATE model_versions SET notes=? WHERE version_id=?", (note, active["version_id"]))
            st.success("Notes saved.")


def make_pdf(app, rid, row):
    x = profile(app, row)
    top = oversight.factors(app, row)
    lines = ["DiabetesGuard AI prediction report", f"Report ID: R-{rid}-{datetime.now():%Y%m%d%H%M%S}",
             f"Prediction ID: {rid}    Time: {row['predicted_at']}",
             f"Model version: {row['version_id'] or 'Not recorded'} ({row['model_used']})", "", "INPUTS",
             *[f"  {n}: {x.iloc[0][n]:g}" for n in x.columns], "", "MODEL OUTPUT",
             f"  {row['predicted_class']}, probability {row['probability']:.1%}, risk {row['risk_category']}, threshold {row['threshold']:.2f}",
             "", "CONTRIBUTING FACTORS (current model)",
             *([f"  {r.Factor}: {r.Contribution:+.3f}" for r in top.itertuples()] if top is not None else ["  Not available"]),
             "", "HUMAN REVIEW", f"  Status: {row['status']}",
             *[f"  {label}: {row[k]}" for k, label in [("assessment", "Assessment"), ("reviewer", "Reviewer"),
               ("reviewed_at", "Reviewed"), ("notes", "Notes")] if isinstance(row[k], str) and row[k]],
             "", "Limitations: trained on the Pima Indians Diabetes dataset (women aged 21+); results may not apply to others.",
             "This is an academic model output, not a diagnosis. Consult a qualified health professional."]
    wrapped = [w for line in lines for w in (textwrap.wrap(line, 90, subsequent_indent="  ") or [""])]
    buf = io.BytesIO()
    with PdfPages(buf) as pdf:
        for start in range(0, len(wrapped), 48):
            fig = Figure(figsize=(8.27, 11.69))
            for i, line in enumerate(wrapped[start:start + 48]):
                fig.text(.08, .94 - i * .0185, line, color="#4B4036", fontsize=10, parse_math=False,
                         weight="bold" if line.isupper() or start + i == 0 else "normal")
            pdf.savefig(fig)
    return buf.getvalue()


def log_report(app, pid):
    with closing(app.history_connection()) as conn, conn:
        conn.execute("INSERT INTO audit_log(prediction_id,event_type,event_at,details) VALUES (?,?,?,?)",
                     (pid, "Report generated", now(), "PDF downloaded"))


def record_tools(app):
    app.hero("PREDICTION MANAGEMENT", "Records & Reports", "Search, compare, check alerts and download reports.")
    d = records(app)
    if d.empty:
        st.info("No predictions yet.")
        return
    a, b, c = st.tabs(["Search and PDF", "Compare", "Alerts"])
    with a:
        f1, f2, f3 = st.columns(3)
        text = f1.text_input("Prediction ID", placeholder="DG-000001", key="rt_text").strip()
        dates = pd.to_datetime(d["predicted_at"]).dt.date
        period = f2.date_input("Date range", value=(dates.min(), dates.max()), key="rt_dates")
        order = f3.selectbox("Sort", ["Newest first", "Oldest first", "Highest probability", "Lowest probability"], key="rt_sort")
        g1, g2, g3 = st.columns(3)
        mask = d.index.str.contains(text, case=False, regex=False)
        for box, label, col, options, key in [
                (g1, "Predicted class", "predicted_class", ["Diabetic", "Non-Diabetic"], "rt_class"),
                (g2, "Risk category", "risk_category", ["Low", "Moderate", "High"], "rt_risk"),
                (g3, "Review status", "status", oversight.STATUSES, "rt_status")]:
            chosen = box.multiselect(label, options, placeholder="All", key=key)
            if chosen:
                mask &= d[col].isin(chosen)
        if len(period) == 2:
            mask &= dates.between(*period)
        found = d[mask].sort_values("probability" if "probability" in order else "prediction_id",
                                    ascending=order.startswith(("Oldest", "Lowest")))
        st.caption(f"{len(found)} of {len(d)} records")
        if found.empty:
            st.info("No records match these filters.")
        else:
            table = found[["predicted_at", "predicted_class", "probability", "risk_category", "status"]].rename_axis("ID").reset_index()
            app.show_table(table, 250)
            st.download_button("Export filtered results (CSV)", app.create_download_csv(table), "search_results.csv", "text/csv")
            rid = st.selectbox("Open record", found.index, key="rt_id")
            row = d.loc[rid]
            app.show_table(row.drop("submission_id").astype(str).rename("Value").rename_axis("Field").reset_index(), 420)
            st.download_button("Download PDF report", make_pdf(app, rid, row), f"{rid}.pdf", "application/pdf",
                               on_click=log_report, args=(app, int(row["prediction_id"])))
    with b:
        l, r = st.columns(2)
        one = l.selectbox("First record", d.index, key="c1")
        two = r.selectbox("Second record", d.index, index=min(1, len(d) - 1), key="c2")
        keys = DB_COLS + ["predicted_class", "probability", "risk_category", "status"]
        app.show_table(pd.DataFrame({"Field": keys, "First": [str(d.loc[one, k]) for k in keys],
                                     "Second": [str(d.loc[two, k]) for k in keys]}), 440)
        for label, frames in [("Inputs", [(n, profile(app, d.loc[n]).iloc[0]) for n in (one, two)]),
                              ("Contributing factors", [(n, f.set_index("Factor")["Contribution"]) for n in (one, two)
                                                        if (f := oversight.factors(app, d.loc[n])) is not None])]:
            fig = go.Figure([go.Bar(name=f"{n} ({i + 1})", x=list(s.index), y=list(s.values), marker_color=COLORS[i])
                             for i, (n, s) in enumerate(frames)])
            fig.update_layout(title=label, barmode="group")
            chart(app, fig)
    with c:
        st.metric("Pending human reviews", int((d["status"] == "Pending Review").sum()))
        if len(d) >= 30:
            for name in drift_table(app, d).query("Severity == 'Significant'")["Feature"]:
                st.warning(f"Potential data drift: {name}")
        rid = st.selectbox("Check a record", d.index, key="al_id")
        row = d.loc[rid]
        items = alerts(app, profile(app, row).iloc[0], row["probability"], row["threshold"])
        show_alerts(items or [("Note", "No alerts for this record.")])


def add_batch(app, out, threshold):
    """Save batch rows once each; the same results added again are ignored."""
    key = hashlib.sha256(out.to_csv(index=False).encode()).hexdigest()[:16]
    for i, row in enumerate(out.to_dict("records")):
        p = row["Predicted_Probability_Class_1"]
        app.save_prediction(f"batch-{key}-{i}", row, p, int(row["Predicted_Class"]), threshold)


def batch_review(app):
    app.hero("BATCH OVERSIGHT", "Batch Human Review", "Each row gets its own assessment and notes.")
    d = records(app)
    d = d[d["submission_id"].str.startswith("batch-")]
    if d.empty:
        st.info("Generate predictions in the Batch Prediction Lab, then add them to the review queue.")
        return
    if st.checkbox("High-risk only"):
        d = d[d["risk_category"] == "High"]
    cols = ["predicted_class", "probability", "risk_category", "status", "assessment", "reviewer", "notes"]
    with st.form("batch_review"):
        edited = st.data_editor(d[cols], key="batch_editor", disabled=cols[:3], column_config={
            "status": st.column_config.SelectboxColumn(options=oversight.STATUSES, required=True),
            "assessment": st.column_config.SelectboxColumn(options=oversight.ASSESSMENTS)})
        if st.form_submit_button("Save edited rows"):
            count = 0
            for rid, row in edited.iterrows():
                new = row.fillna("")
                if new.equals(d.loc[rid, cols].fillna("")):
                    continue
                if new["status"] == "Reviewed" and not new["assessment"]:
                    st.error(f"{rid}: choose an assessment before marking it reviewed.")
                    continue
                pid = int(d.loc[rid, "prediction_id"])
                old = oversight.query(app, "SELECT flagged FROM prediction_reviews WHERE prediction_id=?", (pid,))
                flagged = (old["flagged"].iloc[0] or "").split("; ") if len(old) else []
                count += oversight.save_review(app, pid, new["status"], new["assessment"] or None,
                                               [f for f in flagged if f], new["reviewer"], new["notes"])
            st.success(f"Saved {count} review(s). Open another page and return to refresh the table.")
    pick = st.multiselect("Select rows for bulk status change", d.index, key="bulk_rows")
    if st.button("Mark selected as Requires Further Assessment") and pick:
        for rid in pick:
            r = d.loc[rid]
            old = oversight.query(app, "SELECT flagged FROM prediction_reviews WHERE prediction_id=?", (int(r["prediction_id"]),))
            oversight.save_review(app, int(r["prediction_id"]), "Requires Further Assessment", r["assessment"] if isinstance(r["assessment"], str) else None,
                                  [f for f in ((old["flagged"].iloc[0] or "").split("; ") if len(old) else []) if f],
                                  r["reviewer"] if isinstance(r["reviewer"], str) else "", r["notes"] if isinstance(r["notes"], str) else "")
        st.success("Status updated. Assessments were left as they were.")
    st.download_button("Export batch results with reviews", app.create_download_csv(d.rename_axis("ID").reset_index()),
                       "batch_reviews.csv", "text/csv")
