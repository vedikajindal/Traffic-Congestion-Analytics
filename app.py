import io
import os
import json
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from flask import Flask, render_template, request, jsonify, redirect, url_for, send_file

from models.ml_pipeline import TrafficMLPipeline

app = Flask(__name__)
app.secret_key = "traffic_analytics_key"
app.jinja_env.globals['enumerate'] = enumerate

ROOT      = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(ROOT, "data.csv")
MODEL_DIR = os.path.join(ROOT, "models")
os.makedirs(MODEL_DIR, exist_ok=True)

pipeline = TrafficMLPipeline(DATA_PATH, MODEL_DIR)

MODELS_READY  = False
TRAIN_METRICS = {}

DARK_BG    = "#0f1117"
CARD_BG    = "#1a1f2e"
GRID_COLOR = "#2d3748"
TEXT_COLOR = "#e2e8f0"
ACCENT     = "#63b3ed"
PALETTE    = ["#63b3ed","#68d391","#f6ad55","#fc8181","#b794f4","#76e4f7","#faf089","#f687b3"]

def _apply_dark_style(fig, ax_list=None):
    fig.patch.set_facecolor(CARD_BG)
    for ax in (ax_list or fig.get_axes()):
        ax.set_facecolor(CARD_BG)
        ax.tick_params(colors=TEXT_COLOR, labelsize=8)
        ax.xaxis.label.set_color(TEXT_COLOR)
        ax.yaxis.label.set_color(TEXT_COLOR)
        ax.title.set_color(TEXT_COLOR)
        for spine in ax.spines.values():
            spine.set_edgecolor(GRID_COLOR)
        ax.grid(color=GRID_COLOR, linewidth=0.5)
    return fig

def _fig_to_response(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight",
                facecolor=fig.get_facecolor(), dpi=110)
    plt.close(fig)
    buf.seek(0)
    return send_file(buf, mimetype="image/png")

def try_load_or_train():
    global MODELS_READY, TRAIN_METRICS
    if pipeline.models_exist():
        try:
            metrics = pipeline.load_models()
            TRAIN_METRICS = metrics
            MODELS_READY  = True
            print("[INFO] Pre-trained models loaded successfully.")
            return
        except Exception as e:
            print(f"[WARN] Model files found but failed to load: {e}")

    print("[INFO] No pre-trained models found. Auto-training now (this may take a minute)…")
    try:
        metrics = pipeline.train_all()
        TRAIN_METRICS = metrics
        MODELS_READY  = True
        print("[INFO] Auto-training complete. Models saved.")
    except Exception as e:
        print(f"[ERROR] Auto-training failed: {e}")
        print("[INFO] App will start without models. Visit /train to train manually.")

@app.route("/")
def home():
    stats = {}
    try:
        df = pd.read_csv(DATA_PATH)
        stats = {
            "total_records": f"{len(df):,}",
            "areas":         df["Area Name"].nunique(),
            "roads":         df["Road/Intersection Name"].nunique(),
            "date_range":    f"{df['Date'].min()} → {df['Date'].max()}",
        }
    except Exception:
        stats = {"total_records": "N/A", "areas": "N/A", "roads": "N/A", "date_range": "N/A"}
    return render_template("index.html", stats=stats, models_ready=MODELS_READY)

@app.route("/train", methods=["GET", "POST"])
def train():
    global MODELS_READY, TRAIN_METRICS
    if request.method == "POST":
        try:
            metrics = pipeline.train_all()
            TRAIN_METRICS = metrics
            MODELS_READY  = True
            return jsonify({"status": "success", "metrics": metrics})
        except Exception as e:
            return jsonify({"status": "error", "message": str(e)}), 500
    return render_template("train.html", models_ready=MODELS_READY, metrics=TRAIN_METRICS)

@app.route("/dashboard")
def dashboard():
    if not MODELS_READY:
        return render_template("dashboard.html", models_ready=False, metrics={})
    return render_template("dashboard.html", models_ready=True, metrics=TRAIN_METRICS)

@app.route("/dataset")
def dataset():
    try:
        summary = pipeline.get_dataset_summary()
    except Exception as e:
        summary = {"error": str(e)}
    return render_template("dataset.html", summary=summary)

@app.route("/predict", methods=["GET", "POST"])
def predict():
    opts = pipeline.get_dropdown_options()
    areas         = opts.get("areas", [])
    area_road_map = opts.get("area_road_map", {})
    weather_opts  = opts.get("weather_opts", [])

    prediction_result = None
    form_data = {}

    if request.method == "POST":
        form_data    = request.form.to_dict()
        model_choice = form_data.get("model_choice", "linear")
        try:
            result = pipeline.predict(form_data, model_choice)
            prediction_result = result
        except Exception as e:
            prediction_result = {"error": str(e)}

    return render_template(
        "predict.html",
        models_ready=MODELS_READY,
        areas=areas,
        weather_opts=weather_opts,
        prediction=prediction_result,
        form_data=form_data,
    )

@app.route("/api/area_road_map")
def api_area_road_map():
    opts = pipeline.get_dropdown_options()
    return jsonify(opts.get("area_road_map", {}))

@app.route("/api/metrics")
def api_metrics():
    return jsonify({"models_ready": MODELS_READY, "metrics": TRAIN_METRICS})

@app.route("/api/eda")
def api_eda():
    try:
        data = pipeline.get_eda_data()
        return jsonify(data)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/api/predict", methods=["POST"])
def api_predict():
    if not MODELS_READY:
        return jsonify({"error": "Models not trained yet. Visit /train first."}), 400
    data = request.get_json()
    model_choice = data.pop("model_choice", "linear")
    try:
        result = pipeline.predict(data, model_choice)
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

def _load_df():
    df = pd.read_csv(DATA_PATH)
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    if "Hour" not in df.columns:
        df["Hour"] = df.groupby("Date").cumcount() % 24
    if "DayOfWeek" not in df.columns:
        df["DayOfWeek"] = df["Date"].dt.dayofweek
    if "Month" not in df.columns:
        df["Month"] = df["Date"].dt.month
    if "is_weekend" not in df.columns:
        df["is_weekend"] = (df["DayOfWeek"] >= 5).astype(int)
    if "is_peak_hour" not in df.columns:
        df["is_peak_hour"] = df["Hour"].apply(
            lambda h: 1 if (7 <= h <= 10 or 17 <= h <= 20) else 0
        )
    return df

@app.route("/chart/r2_comparison")
def chart_r2_comparison():
    if not MODELS_READY:
        return ("", 204)
    m = TRAIN_METRICS
    labels = ["Linear\nRegression", "Random\nForest"]
    values = [m["linear"]["r2"], m["rf"]["r2"]]
    colors = ["#63b3ed", "#68d391"]

    fig, ax = plt.subplots(figsize=(5, 3))
    bars = ax.bar(labels, values, color=colors, width=0.4, zorder=3)
    ax.set_ylim(0, 1)
    ax.set_ylabel("R² Score", fontsize=9)
    ax.set_title("Model Comparison – R² Score", fontsize=10, pad=8)
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.2f"))
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                f"{val:.4f}", ha="center", va="bottom", color=TEXT_COLOR, fontsize=9)
    _apply_dark_style(fig)
    ax.set_axisbelow(True)
    return _fig_to_response(fig)

@app.route("/chart/mse_comparison")
def chart_mse_comparison():
    if not MODELS_READY:
        return ("", 204)
    m = TRAIN_METRICS
    labels = ["Linear\nRegression", "Random\nForest"]
    values = [m["linear"]["mse"], m["rf"]["mse"]]
    colors = ["#fc8181", "#f6ad55"]

    fig, ax = plt.subplots(figsize=(5, 3))
    bars = ax.bar(labels, values, color=colors, width=0.4, zorder=3)
    ax.set_ylabel("MSE", fontsize=9)
    ax.set_title("Model Comparison – MSE", fontsize=10, pad=8)
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() * 1.01,
                f"{val:.2f}", ha="center", va="bottom", color=TEXT_COLOR, fontsize=9)
    _apply_dark_style(fig)
    ax.set_axisbelow(True)
    return _fig_to_response(fig)

@app.route("/chart/actual_vs_predicted")
def chart_actual_vs_predicted():
    if not MODELS_READY or "chart" not in TRAIN_METRICS:
        return ("", 204)
    c = TRAIN_METRICS["chart"]
    actual  = np.array(c["actual"])
    pred_lr = np.array(c["pred_lr"])
    pred_rf = np.array(c["pred_rf"])

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.scatter(actual, pred_lr, alpha=0.35, s=18, color="#63b3ed", label="Linear Regression", zorder=2)
    ax.scatter(actual, pred_rf, alpha=0.35, s=18, color="#68d391", label="Random Forest",     zorder=2)
    ax.plot([0, 100], [0, 100], "--", color="#94a3b8", linewidth=1.5, label="Perfect (y=x)", zorder=3)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.set_xlabel("Actual Congestion Level",    fontsize=9)
    ax.set_ylabel("Predicted Congestion Level", fontsize=9)
    ax.set_title("Actual vs Predicted – Congestion Level (sample of 300 test points)", fontsize=10, pad=8)
    legend = ax.legend(fontsize=8, facecolor=CARD_BG, edgecolor=GRID_COLOR, labelcolor=TEXT_COLOR)
    _apply_dark_style(fig)
    ax.set_axisbelow(True)
    plt.tight_layout()
    return _fig_to_response(fig)

@app.route("/chart/weather_freq")
def chart_weather_freq():
    df = _load_df()
    freq = df["Weather Conditions"].value_counts()
    fig, ax = plt.subplots(figsize=(4.5, 3.5))
    wedges, texts, autotexts = ax.pie(
        freq.values, labels=freq.index, autopct="%1.0f%%",
        colors=PALETTE[:len(freq)], startangle=140,
        textprops={"color": TEXT_COLOR, "fontsize": 8},
        wedgeprops={"linewidth": 0}
    )
    for at in autotexts:
        at.set_fontsize(7)
    ax.set_title("Weather Distribution", fontsize=10, color=TEXT_COLOR, pad=6)
    fig.patch.set_facecolor(CARD_BG)
    plt.tight_layout()
    return _fig_to_response(fig)

@app.route("/chart/congestion_dist")
def chart_congestion_dist():
    df = _load_df()
    bins   = [0, 25, 50, 75, 100]
    raw_labels = ["Low (0-25)","Moderate (25-50)","High (50-75)","Very High (75-100)"]
    show_labels = ["Low\n(0-25)", "Moderate\n(25-50)", "High\n(50-75)", "V.High\n(75-100)"]
    colors = ["#22c55e", "#f59e0b", "#f97316", "#ef4444"]
    df["cong_bin"] = pd.cut(df["Congestion Level"], bins=bins,
                            labels=raw_labels, include_lowest=True)
    counts = df["cong_bin"].value_counts().reindex(raw_labels, fill_value=0)

    fig, ax = plt.subplots(figsize=(4.5, 3))
    ax.bar(show_labels, counts.values, color=colors, zorder=3)
    ax.set_ylabel("Count", fontsize=9)
    ax.set_title("Congestion Distribution", fontsize=10, pad=6)
    _apply_dark_style(fig)
    ax.set_axisbelow(True)
    plt.tight_layout()
    return _fig_to_response(fig)

@app.route("/chart/area_freq")
def chart_area_freq():
    df = _load_df()
    freq = df["Area Name"].value_counts()
    fig, ax = plt.subplots(figsize=(4.5, 3))
    ax.bar(range(len(freq)), freq.values, color=ACCENT, alpha=0.8, zorder=3)
    ax.set_xticks(range(len(freq)))
    ax.set_xticklabels([a.split(" ")[0] for a in freq.index], rotation=30, ha="right", fontsize=7)
    ax.set_ylabel("Count", fontsize=9)
    ax.set_title("Records by Area", fontsize=10, pad=6)
    _apply_dark_style(fig)
    ax.set_axisbelow(True)
    plt.tight_layout()
    return _fig_to_response(fig)

@app.route("/chart/roadwork_freq")
def chart_roadwork_freq():
    df = _load_df()
    freq = df["Roadwork and Construction Activity"].value_counts()
    fig, ax = plt.subplots(figsize=(4.5, 3.5))
    ax.pie(freq.values, labels=freq.index, autopct="%1.0f%%",
           colors=["#ef4444", "#22c55e"], startangle=90,
           textprops={"color": TEXT_COLOR, "fontsize": 9},
           wedgeprops={"linewidth": 0})
    ax.set_title("Roadwork Activity", fontsize=10, color=TEXT_COLOR, pad=6)
    fig.patch.set_facecolor(CARD_BG)
    plt.tight_layout()
    return _fig_to_response(fig)

@app.route("/chart/hourly_traffic")
def chart_hourly_traffic():
    df = _load_df()
    hourly = df.groupby("Hour")["Traffic Volume"].mean()
    fig, ax = plt.subplots(figsize=(5.5, 3))
    ax.bar(hourly.index, hourly.values, color=ACCENT, alpha=0.8, zorder=3)
    ax.set_xlabel("Hour of Day", fontsize=9)
    ax.set_ylabel("Avg Traffic Volume", fontsize=9)
    ax.set_title("Hourly Traffic Volume", fontsize=10, pad=6)
    ax.set_xticks(range(0, 24, 2))
    _apply_dark_style(fig)
    ax.set_axisbelow(True)
    plt.tight_layout()
    return _fig_to_response(fig)

@app.route("/chart/monthly_trend")
def chart_monthly_trend():
    df = _load_df()
    monthly = df.groupby("Month")["Congestion Level"].mean()
    mnames  = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
    labels  = [mnames[int(m)-1] for m in monthly.index]
    fig, ax = plt.subplots(figsize=(5.5, 3))
    ax.plot(labels, monthly.values, color="#f6ad55", linewidth=2, marker="o", markersize=4, zorder=3)
    ax.fill_between(labels, monthly.values, alpha=0.15, color="#f6ad55")
    ax.set_ylabel("Avg Congestion Level", fontsize=9)
    ax.set_title("Monthly Congestion Trend", fontsize=10, pad=6)
    _apply_dark_style(fig)
    ax.set_axisbelow(True)
    plt.tight_layout()
    return _fig_to_response(fig)

@app.route("/chart/weather_speed")
def chart_weather_speed():
    df = _load_df()
    ws = df.groupby("Weather Conditions")["Average Speed"].mean().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(5.5, 3))
    ax.bar(range(len(ws)), ws.values, color=PALETTE[:len(ws)], zorder=3)
    ax.set_xticks(range(len(ws)))
    ax.set_xticklabels(ws.index, rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("Avg Speed (km/h)", fontsize=9)
    ax.set_title("Weather vs Avg Speed", fontsize=10, pad=6)
    _apply_dark_style(fig)
    ax.set_axisbelow(True)
    plt.tight_layout()
    return _fig_to_response(fig)

@app.route("/chart/signal_compliance")
def chart_signal_compliance():
    df = _load_df()
    sig = df.groupby("Area Name")["Traffic Signal Compliance"].mean().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(5.5, 3))
    ax.bar(range(len(sig)), sig.values, color="#68d391", alpha=0.8, zorder=3)
    ax.set_xticks(range(len(sig)))
    ax.set_xticklabels([a.split(" ")[0] for a in sig.index], rotation=30, ha="right", fontsize=7)
    ax.set_ylabel("Avg Compliance %", fontsize=9)
    ax.set_title("Signal Compliance by Area", fontsize=10, pad=6)
    ax.set_ylim(60, 100)
    _apply_dark_style(fig)
    ax.set_axisbelow(True)
    plt.tight_layout()
    return _fig_to_response(fig)

@app.route("/chart/congestion_by_location")
def chart_congestion_by_location():
    df = _load_df()
    lc = df.groupby("Area Name")["Congestion Level"].mean().sort_values(ascending=False)
    colors = ["#ef4444" if v >= 75 else "#f97316" if v >= 50 else "#f59e0b" for v in lc.values]
    fig, ax = plt.subplots(figsize=(5.5, 3))
    ax.bar(range(len(lc)), lc.values, color=colors, zorder=3)
    ax.set_xticks(range(len(lc)))
    ax.set_xticklabels([a.split(" ")[0] for a in lc.index], rotation=30, ha="right", fontsize=7)
    ax.set_ylabel("Avg Congestion Level", fontsize=9)
    ax.set_title("Congestion by Location", fontsize=10, pad=6)
    _apply_dark_style(fig)
    ax.set_axisbelow(True)
    plt.tight_layout()
    return _fig_to_response(fig)

@app.route("/chart/weather_impact")
def chart_weather_impact():
    df = _load_df()
    wi = df.groupby("Weather Conditions")["Congestion Level"].mean().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(5.5, 3))
    ax.bar(range(len(wi)), wi.values, color=PALETTE[:len(wi)], zorder=3)
    ax.set_xticks(range(len(wi)))
    ax.set_xticklabels(wi.index, rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("Avg Congestion Level", fontsize=9)
    ax.set_title("Weather Impact on Congestion", fontsize=10, pad=6)
    _apply_dark_style(fig)
    ax.set_axisbelow(True)
    plt.tight_layout()
    return _fig_to_response(fig)

@app.route("/chart/speed_vs_volume")
def chart_speed_vs_volume():
    df = _load_df()
    sample = df.sample(min(500, len(df)), random_state=42)
    fig, ax = plt.subplots(figsize=(5.5, 3.5))
    ax.scatter(sample["Average Speed"], sample["Traffic Volume"],
               alpha=0.3, s=12, color=ACCENT, zorder=2)
    ax.set_xlabel("Speed (km/h)", fontsize=9)
    ax.set_ylabel("Traffic Volume",  fontsize=9)
    ax.set_title("Speed vs Volume", fontsize=10, pad=6)
    _apply_dark_style(fig)
    ax.set_axisbelow(True)
    plt.tight_layout()
    return _fig_to_response(fig)

@app.route("/chart/day_hour_heatmap")
def chart_day_hour_heatmap():
    df = _load_df()
    day_names = ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"]
    pivot = df.groupby(["DayOfWeek","Hour"])["Congestion Level"].mean().unstack(fill_value=0)
    pivot.index = [day_names[i] for i in pivot.index]

    fig, ax = plt.subplots(figsize=(10, 3.2))
    sns.heatmap(pivot, ax=ax, cmap="YlOrRd", linewidths=0.3, linecolor=DARK_BG,
                annot=False, cbar_kws={"shrink": 0.8})
    ax.set_xlabel("Hour of Day", fontsize=9)
    ax.set_ylabel("Day of Week",  fontsize=9)
    ax.set_title("Day x Hour Congestion Heatmap", fontsize=10, pad=6, color=TEXT_COLOR)
    ax.tick_params(colors=TEXT_COLOR, labelsize=8)
    cbar = ax.collections[0].colorbar
    cbar.ax.tick_params(colors=TEXT_COLOR, labelsize=8)
    fig.patch.set_facecolor(CARD_BG)
    ax.set_facecolor(CARD_BG)
    plt.tight_layout()
    return _fig_to_response(fig)

@app.route("/chart/correlation_matrix")
def chart_correlation_matrix():
    df = _load_df()
    corr_cols = ["Traffic Volume","Average Speed","Congestion Level",
                 "Road Capacity Utilization","Traffic Signal Compliance",
                 "Parking Usage","Incident Reports","Environmental Impact"]
    corr_cols = [c for c in corr_cols if c in df.columns]
    corr = df[corr_cols].corr()
    short_labels = [c.replace("Road Capacity Utilization","RoadCapUtil")
                     .replace("Traffic Signal Compliance","SignalCompl")
                     .replace("Traffic Volume","TrafficVol")
                     .replace("Average Speed","AvgSpeed")
                     .replace("Congestion Level","Congestion")
                     .replace("Parking Usage","Parking")
                     .replace("Incident Reports","Incidents")
                     .replace("Environmental Impact","EnvImpact")
                   for c in corr_cols]
    corr.index   = short_labels
    corr.columns = short_labels

    fig, ax = plt.subplots(figsize=(6.5, 5))
    sns.heatmap(corr, ax=ax, cmap="coolwarm", center=0, vmin=-1, vmax=1,
                annot=True, fmt=".2f", annot_kws={"size": 7},
                linewidths=0.4, linecolor=DARK_BG,
                cbar_kws={"shrink": 0.8})
    ax.set_title("Correlation Matrix", fontsize=10, pad=6, color=TEXT_COLOR)
    ax.tick_params(colors=TEXT_COLOR, labelsize=7.5)
    cbar = ax.collections[0].colorbar
    cbar.ax.tick_params(colors=TEXT_COLOR, labelsize=8)
    fig.patch.set_facecolor(CARD_BG)
    ax.set_facecolor(CARD_BG)
    plt.tight_layout()
    return _fig_to_response(fig)

@app.route("/chart/high_congestion_zones")
def chart_high_congestion_zones():
    df = _load_df()
    high = df[df["Congestion Level"] >= 75]
    hz = (high.groupby("Road/Intersection Name")
               .size()
               .reset_index(name="count")
               .sort_values("count", ascending=True)
               .tail(10))

    fig, ax = plt.subplots(figsize=(6, 3.5))
    colors = plt.cm.YlOrRd(np.linspace(0.4, 0.9, len(hz)))
    ax.barh(range(len(hz)), hz["count"].values, color=colors, zorder=3)
    ax.set_yticks(range(len(hz)))
    ax.set_yticklabels(hz["Road/Intersection Name"].values, fontsize=7.5)
    ax.set_xlabel("High-Congestion Occurrences", fontsize=9)
    ax.set_title("High Congestion Zones (>=75%)", fontsize=10, pad=6)
    _apply_dark_style(fig)
    ax.set_axisbelow(True)
    plt.tight_layout()
    return _fig_to_response(fig)

if __name__ == "__main__":
    try_load_or_train()
    app.run(debug=True, port=5000)
