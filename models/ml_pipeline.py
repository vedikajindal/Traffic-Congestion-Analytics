import os
import json
import numpy as np
import pandas as pd
import joblib
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection    import train_test_split
from sklearn.preprocessing      import LabelEncoder, StandardScaler
from sklearn.linear_model       import LinearRegression
from sklearn.ensemble           import RandomForestRegressor
from sklearn.metrics            import r2_score, mean_squared_error

class TrafficMLPipeline:

    TARGET = "Congestion Level"

    NUMERIC_FEATURES = [
        "Hour", "DayOfWeek", "Month",
        "is_weekend", "is_peak_hour",
        "Traffic Volume", "Average Speed",
        "Traffic Signal Compliance",
    ]

    CATEGORICAL_FEATURES = [
        "Area Name",
        "Road/Intersection Name",
        "Weather Conditions",
    ]

    def __init__(self, data_path: str, model_dir: str):
        self.data_path  = data_path
        self.model_dir  = model_dir
        os.makedirs(model_dir, exist_ok=True)
        self.lr_model      = None
        self.rf_model      = None
        self.scaler        = None
        self.encoders      = {}
        self.metrics       = {}
        self.feature_names = []
        self._area_road_map     = {}
        self._weather_speed_map = {}
        self._area_volume_map   = {}
        self._signal_compliance = 75.0
        self._df_cache = None

    def _load_df(self):
        if self._df_cache is not None:
            return self._df_cache
        df = pd.read_csv(self.data_path)
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
        df["Hour"]       = df.groupby("Date").cumcount() % 24
        df["DayOfWeek"]  = df["Date"].dt.dayofweek
        df["Month"]      = df["Date"].dt.month
        df["is_weekend"]  = (df["DayOfWeek"] >= 5).astype(int)
        df["is_peak_hour"] = df["Hour"].apply(
            lambda h: 1 if (7 <= h <= 10 or 17 <= h <= 20) else 0
        )
        self._df_cache = df
        return df

    def prepare_data(self):
        print("[PIPELINE] Loading dataset …")
        df = self._load_df().copy()
        print(f"[PIPELINE] Raw shape: {df.shape}")
        df = df.dropna(subset=[self.TARGET])
        for col in self.NUMERIC_FEATURES:
            if col in df.columns:
                df[col] = df[col].fillna(df[col].median())
        for col in self.CATEGORICAL_FEATURES:
            if col in df.columns:
                df[col] = df[col].fillna(df[col].mode()[0])
        df = df.drop_duplicates()
        print(f"[PIPELINE] Clean shape: {df.shape}")

        self._area_road_map = (
            df.groupby("Area Name")["Road/Intersection Name"]
              .apply(lambda x: sorted(x.unique().tolist())).to_dict()
        )
        self._weather_speed_map = df.groupby("Weather Conditions")["Average Speed"].median().to_dict()
        self._area_volume_map   = df.groupby("Area Name")["Traffic Volume"].median().to_dict()
        self._signal_compliance = float(df["Traffic Signal Compliance"].median())

        joblib.dump(self._area_road_map,     os.path.join(self.model_dir, "area_road_map.pkl"))
        joblib.dump(self._weather_speed_map, os.path.join(self.model_dir, "weather_speed_map.pkl"))
        joblib.dump(self._area_volume_map,   os.path.join(self.model_dir, "area_volume_map.pkl"))
        joblib.dump(self._signal_compliance, os.path.join(self.model_dir, "signal_compliance.pkl"))

        self.encoders = {}
        for col in self.CATEGORICAL_FEATURES:
            if col in df.columns:
                le = LabelEncoder()
                df[col + "_enc"] = le.fit_transform(df[col].astype(str))
                self.encoders[col] = le

        num_cols = [c for c in self.NUMERIC_FEATURES if c in df.columns]
        enc_cols = [c + "_enc" for c in self.CATEGORICAL_FEATURES if c in df.columns]
        self.feature_names = num_cols + enc_cols

        X = df[self.feature_names].values
        y = df[self.TARGET].values
        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X)
        print(f"[PIPELINE] Features ({len(self.feature_names)}): {self.feature_names}")
        return X_scaled, y

    def train_all(self) -> dict:
        X, y = self.prepare_data()
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        print(f"[PIPELINE] Train: {X_train.shape[0]} | Test: {X_test.shape[0]}")

        print("\n[PIPELINE] Training Linear Regression …")
        self.lr_model = LinearRegression()
        self.lr_model.fit(X_train, y_train)
        y_pred_lr = self.lr_model.predict(X_test)
        lr_r2  = r2_score(y_test, y_pred_lr)
        lr_mse = mean_squared_error(y_test, y_pred_lr)
        print(f"  R2={lr_r2:.4f} MSE={lr_mse:.4f}")

        print("\n[PIPELINE] Training Random Forest …")
        self.rf_model = RandomForestRegressor(n_estimators=150, max_depth=12, min_samples_split=5, random_state=42, n_jobs=-1)
        self.rf_model.fit(X_train, y_train)
        y_pred_rf = self.rf_model.predict(X_test)
        rf_r2  = r2_score(y_test, y_pred_rf)
        rf_mse = mean_squared_error(y_test, y_pred_rf)
        print(f"  R2={rf_r2:.4f} MSE={rf_mse:.4f}")

        self.metrics = {
            "linear": {"r2": round(lr_r2,4), "mse": round(lr_mse,4), "name": "Linear Regression"},
            "rf":     {"r2": round(rf_r2,4), "mse": round(rf_mse,4), "name": "Random Forest Regressor"},
            "train_size": int(X_train.shape[0]),
            "test_size":  int(X_test.shape[0]),
            "features":   self.feature_names,
        }
        rng = np.random.default_rng(0)
        idx = rng.choice(len(y_test), size=min(300, len(y_test)), replace=False)
        self.metrics["chart"] = {
            "actual":  y_test[idx].round(2).tolist(),
            "pred_lr": y_pred_lr[idx].round(2).tolist(),
            "pred_rf": y_pred_rf[idx].round(2).tolist(),
        }
        self._save_models()
        print("\n[PIPELINE] All models saved")
        return self.metrics

    def _save_models(self):
        joblib.dump(self.lr_model,      os.path.join(self.model_dir, "lr_model.pkl"))
        joblib.dump(self.rf_model,      os.path.join(self.model_dir, "rf_model.pkl"))
        joblib.dump(self.scaler,        os.path.join(self.model_dir, "scaler.pkl"))
        joblib.dump(self.encoders,      os.path.join(self.model_dir, "encoders.pkl"))
        joblib.dump(self.feature_names, os.path.join(self.model_dir, "features.pkl"))
        with open(os.path.join(self.model_dir, "metrics.json"), "w") as f:
            json.dump(self.metrics, f, indent=2)

    def models_exist(self) -> bool:
        required = ["lr_model.pkl", "rf_model.pkl", "scaler.pkl",
                    "encoders.pkl", "features.pkl", "metrics.json"]
        return all(os.path.exists(os.path.join(self.model_dir, f)) for f in required)

    def load_models(self) -> dict:
        if not self.models_exist():
            raise FileNotFoundError(
                f"No saved models in '{self.model_dir}'. "
                "Visit /train to train and save the models first."
            )
        self.lr_model      = joblib.load(os.path.join(self.model_dir, "lr_model.pkl"))
        self.rf_model      = joblib.load(os.path.join(self.model_dir, "rf_model.pkl"))
        self.scaler        = joblib.load(os.path.join(self.model_dir, "scaler.pkl"))
        self.encoders      = joblib.load(os.path.join(self.model_dir, "encoders.pkl"))
        self.feature_names = joblib.load(os.path.join(self.model_dir, "features.pkl"))
        with open(os.path.join(self.model_dir, "metrics.json")) as f:
            self.metrics = json.load(f)
        try:
            self._area_road_map     = joblib.load(os.path.join(self.model_dir, "area_road_map.pkl"))
            self._weather_speed_map = joblib.load(os.path.join(self.model_dir, "weather_speed_map.pkl"))
            self._area_volume_map   = joblib.load(os.path.join(self.model_dir, "area_volume_map.pkl"))
            self._signal_compliance = joblib.load(os.path.join(self.model_dir, "signal_compliance.pkl"))
        except Exception:
            pass
        return self.metrics

    def predict(self, form_data: dict, model_choice: str = "linear") -> dict:
        if self.lr_model is None or self.rf_model is None:
            raise RuntimeError("Models not trained. Call train_all() first.")

        hour        = int(form_data.get("Hour", 8) or 8)
        day_of_week = int(form_data.get("DayOfWeek", 0) or 0)
        month       = int(form_data.get("Month", 1) or 1)
        area        = str(form_data.get("Area Name", "") or "")
        road        = str(form_data.get("Road/Intersection Name", "") or "")
        weather     = str(form_data.get("Weather Conditions", "Clear") or "Clear")

        is_weekend   = 1 if day_of_week >= 5 else 0
        is_peak_hour = 1 if (7 <= hour <= 10 or 17 <= hour <= 20) else 0

        vol_vals = list(self._area_volume_map.values())
        traffic_volume    = float(self._area_volume_map.get(area, np.mean(vol_vals) if vol_vals else 29000))
        avg_speed         = float(self._weather_speed_map.get(weather, 35.0))
        signal_compliance = float(self._signal_compliance or 75.0)

        row = {
            "Hour": float(hour), "DayOfWeek": float(day_of_week), "Month": float(month),
            "is_weekend": float(is_weekend), "is_peak_hour": float(is_peak_hour),
            "Traffic Volume": traffic_volume, "Average Speed": avg_speed,
            "Traffic Signal Compliance": signal_compliance,
        }

        for col in self.CATEGORICAL_FEATURES:
            le  = self.encoders.get(col)
            val = str(form_data.get(col, "") or "")
            if le is not None and val in le.classes_:
                row[col + "_enc"] = int(le.transform([val])[0])
            else:
                row[col + "_enc"] = 0

        X_raw    = np.array([[row[f] for f in self.feature_names]])
        X_scaled = self.scaler.transform(X_raw)
        model      = self.rf_model if model_choice == "rf" else self.lr_model
        model_name = "Random Forest Regressor" if model_choice == "rf" else "Linear Regression"
        prediction = float(model.predict(X_scaled)[0])
        prediction = max(0.0, min(100.0, round(prediction, 2)))
        label, colour = self._congestion_label(prediction)
        return {"prediction": prediction, "label": label, "colour": colour, "model_name": model_name}

    def get_dataset_summary(self) -> dict:
        df = self._load_df()
        numeric_cols = ["Traffic Volume", "Average Speed", "Congestion Level",
                        "Road Capacity Utilization", "Traffic Signal Compliance"]
        stats = {}
        for col in numeric_cols:
            if col in df.columns:
                s = df[col].describe()
                stats[col] = {k: round(float(v),2) for k, v in s.items()
                              if k in ["mean","std","min","25%","50%","75%","max","count"]}
        bins   = [0,25,50,75,100]
        labels = ["Low (0-25)","Moderate (25-50)","High (50-75)","Very High (75-100)"]
        df2 = df.copy()
        df2["cong_bin"] = pd.cut(df2["Congestion Level"], bins=bins, labels=labels, include_lowest=True)
        return {
            "rows": int(len(df)), "cols": int(len(df.columns)),
            "missing": int(df.isnull().sum().sum()),
            "missing_per_col": {k: int(v) for k,v in df.isnull().sum().items()},
            "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
            "stats": stats,
            "weather_freq": {k: int(v) for k,v in df["Weather Conditions"].value_counts().items()},
            "area_freq":    {k: int(v) for k,v in df["Area Name"].value_counts().items()},
            "roadwork_freq":{k: int(v) for k,v in df["Roadwork and Construction Activity"].value_counts().items()},
            "congestion_dist": {k: int(v) for k,v in df2["cong_bin"].value_counts().items()},
        }

    def get_eda_data(self) -> dict:
        df = self._load_df().copy()
        eda = {}

        hourly = df.groupby("Hour")["Traffic Volume"].mean().reset_index()
        eda["hourly_traffic"] = {"hours": hourly["Hour"].tolist(), "volumes": hourly["Traffic Volume"].round(0).tolist()}

        bins   = [0,25,50,75,100]
        labels = ["Low (0-25)","Moderate (25-50)","High (50-75)","Very High (75-100)"]
        df["cong_bin"] = pd.cut(df["Congestion Level"], bins=bins, labels=labels, include_lowest=True)
        cong_counts = df["cong_bin"].value_counts()
        eda["congestion_dist"] = {"labels": labels, "counts": [int(cong_counts.get(l,0)) for l in labels]}

        sample = df.sample(min(500, len(df)), random_state=42)
        eda["speed_vs_volume"] = {"speed": sample["Average Speed"].round(2).tolist(), "volume": sample["Traffic Volume"].tolist()}

        day_hour = df.groupby(["DayOfWeek","Hour"])["Congestion Level"].mean().reset_index()
        day_names   = ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"]
        hours_avail = sorted(df["Hour"].unique().tolist())
        matrix = []
        for d in range(7):
            row_data = []
            for h in hours_avail:
                val = day_hour[(day_hour["DayOfWeek"]==d)&(day_hour["Hour"]==h)]["Congestion Level"]
                row_data.append(round(float(val.values[0]),1) if len(val)>0 else 0)
            matrix.append(row_data)
        eda["day_hour_heatmap"] = {"days": day_names, "hours": [str(h) for h in hours_avail], "matrix": matrix}

        monthly = df.groupby("Month")["Congestion Level"].mean().reset_index()
        mnames  = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
        eda["monthly_trend"] = {"months": [mnames[int(m)-1] for m in monthly["Month"]], "congestion": monthly["Congestion Level"].round(2).tolist()}

        ws = df.groupby("Weather Conditions")["Average Speed"].mean().reset_index()
        eda["weather_speed"] = {"weather": ws["Weather Conditions"].tolist(), "speed": ws["Average Speed"].round(2).tolist()}

        sig = df.groupby("Area Name")["Traffic Signal Compliance"].mean().reset_index()
        eda["signal_compliance"] = {"areas": sig["Area Name"].tolist(), "compliance": sig["Traffic Signal Compliance"].round(2).tolist()}

        corr_cols = ["Traffic Volume","Average Speed","Congestion Level","Road Capacity Utilization","Traffic Signal Compliance","Parking Usage","Incident Reports","Environmental Impact"]
        corr_cols = [c for c in corr_cols if c in df.columns]
        corr = df[corr_cols].corr().round(2)
        eda["correlation"] = {"labels": corr_cols, "matrix": corr.values.tolist()}

        lc = df.groupby("Area Name")["Congestion Level"].mean().reset_index().sort_values("Congestion Level", ascending=False)
        eda["congestion_by_location"] = {"areas": lc["Area Name"].tolist(), "congestion": lc["Congestion Level"].round(2).tolist()}

        peak_df = df[df["is_peak_hour"]==1]
        off_df  = df[df["is_peak_hour"]==0]
        eda["peak_analysis"] = {
            "peak_avg_congestion": round(float(peak_df["Congestion Level"].mean()),2),
            "off_avg_congestion":  round(float(off_df["Congestion Level"].mean()),2),
            "peak_avg_speed":      round(float(peak_df["Average Speed"].mean()),2),
            "off_avg_speed":       round(float(off_df["Average Speed"].mean()),2),
            "peak_count": int(len(peak_df)), "off_count": int(len(off_df)),
        }

        wi = df.groupby("Weather Conditions")["Congestion Level"].mean().reset_index().sort_values("Congestion Level", ascending=False)
        eda["weather_impact"] = {"weather": wi["Weather Conditions"].tolist(), "congestion": wi["Congestion Level"].round(2).tolist()}

        high = df[df["Congestion Level"]>=75]
        hz   = high.groupby("Road/Intersection Name").size().reset_index(name="count").sort_values("count",ascending=False).head(10)
        eda["high_congestion_zones"] = {"roads": hz["Road/Intersection Name"].tolist(), "counts": hz["count"].tolist()}

        return eda

    def get_dropdown_options(self) -> dict:
        df = self._load_df()
        return {
            "areas":         sorted(df["Area Name"].unique().tolist()),
            "area_road_map": df.groupby("Area Name")["Road/Intersection Name"].apply(lambda x: sorted(x.unique().tolist())).to_dict(),
            "weather_opts":  sorted(df["Weather Conditions"].unique().tolist()),
        }

    @staticmethod
    def _congestion_label(value: float):
        if value < 25:   return "Low",       "#22c55e"
        elif value < 50: return "Moderate",  "#f59e0b"
        elif value < 75: return "High",      "#f97316"
        else:            return "Very High", "#ef4444"
