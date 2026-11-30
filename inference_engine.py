"""
Advanced Anomaly Detection for Industrial Pumps
Phase 2: Real-Time Inference Engine

Handles live data preprocessing and genuine ML inference using the trained
IsolationForest artifact (model.pkl) and StandardScaler (scaler.pkl).
"""

import json
import os
import time
import warnings

import joblib
import numpy as np
import pandas as pd

try:
    import psutil
    PSUTIL_AVAILABLE = True
except ImportError:
    PSUTIL_AVAILABLE = False

try:
    import tensorflow as tf
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False

from collections import deque

# --- Configuration ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ISOLATION_FOREST_PATH = os.path.join(BASE_DIR, 'model.pkl')
LSTM_MODEL_PATH = os.path.join(BASE_DIR, 'lstm_model.h5')
SCALER_PATH = os.path.join(BASE_DIR, 'scaler.pkl')
THRESHOLD_PATH = os.path.join(BASE_DIR, 'threshold.json')
WINDOW_SIZE = 30
Z_SCORE_SENSOR_THRESHOLD = 3.0

FEATURES = [
    'Motor_RPM',
    'Bearing_Temperature_C',
    'Oil_Pressure_bar',
    'Vibration_mm_s',
    'Flow_Rate_L_min',
    'Suction_Pressure_bar',
    'Discharge_Pressure_bar',
    'Motor_Current_A',
    'Casing_Temperature_C',
    'Ambient_Temperature_C',
]


class AnomalyInferenceEngine:
    """Runs deterministic anomaly detection using trained ML artifacts."""

    def __init__(self):
        self.FEATURES = FEATURES
        self.model = None
        self.model_type = None
        self.scaler = None
        self.scaler_features = list(FEATURES)
        self.threshold = 0.0
        self.lstm_threshold = None
        self.load_error = None
        self.buffer = deque(maxlen=WINDOW_SIZE)
        self.anomaly_count_total = 0
        self.anomaly_count_last_hour = 0
        self.anomaly_timestamps = []
        self.sensor_anomaly_counts = {f: 0 for f in FEATURES}
        self.previous_sensor_states = {f: "NORMAL" for f in FEATURES}

        self.load_assets()

    def load_assets(self):
        """Load trained scaler, threshold metadata, and ML model from BASE_DIR."""
        errors = []

        # 1. Load StandardScaler
        if os.path.exists(SCALER_PATH):
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    self.scaler = joblib.load(SCALER_PATH)
                if hasattr(self.scaler, 'feature_names_in_'):
                    self.scaler_features = list(self.scaler.feature_names_in_)
                print(f"Scaler loaded from {SCALER_PATH} ({type(self.scaler).__name__})")
            except Exception as exc:
                errors.append(f"Failed to load scaler.pkl: {exc}")
        else:
            errors.append(f"Missing required scaler artifact: {SCALER_PATH}")

        # 2. Load threshold.json metadata (LSTM MAE threshold if present)
        if os.path.exists(THRESHOLD_PATH):
            try:
                with open(THRESHOLD_PATH, 'r', encoding='utf-8') as f:
                    self.lstm_threshold = float(json.load(f).get('anomaly_threshold', 0.05))
                print(f"Threshold metadata loaded from {THRESHOLD_PATH}: {self.lstm_threshold:.5f}")
            except Exception as exc:
                print(f"Warning: Could not parse threshold.json: {exc}")

        # 3. Load trained IsolationForest model (model.pkl)
        if os.path.exists(ISOLATION_FOREST_PATH):
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    loaded_model = joblib.load(ISOLATION_FOREST_PATH)

                expected_features = getattr(loaded_model, 'n_features_in_', None)
                if expected_features is not None and expected_features != len(self.FEATURES):
                    raise ValueError(
                        f"Model expects {expected_features} features, but {len(self.FEATURES)} are configured."
                    )

                self.model = loaded_model
                self.model_type = type(loaded_model).__name__
                # IsolationForest flags anomalies when decision_function(X) < 0.0
                # Equivalently, anomaly_score = -decision_function(X) > 0.0
                self.threshold = 0.0
                print(
                    f"Model loaded from {ISOLATION_FOREST_PATH} "
                    f"({self.model_type}, n_features={expected_features})"
                )
            except Exception as exc:
                errors.append(f"Failed to load model.pkl: {exc}")
        elif os.path.exists(LSTM_MODEL_PATH) and TF_AVAILABLE:
            try:
                self.model = tf.keras.models.load_model(LSTM_MODEL_PATH)
                self.model_type = "LSTMAutoencoder"
                self.threshold = self.lstm_threshold if self.lstm_threshold is not None else 0.05
                print(f"Model loaded from {LSTM_MODEL_PATH} (LSTMAutoencoder)")
            except Exception as exc:
                errors.append(f"Failed to load lstm_model.h5: {exc}")
        else:
            errors.append(
                f"No usable trained model found (checked {ISOLATION_FOREST_PATH} and {LSTM_MODEL_PATH})."
            )

        self.load_error = "; ".join(errors) if errors else None
        if self.load_error:
            print(f"[ERROR] Inference asset error: {self.load_error}")

    def is_ready(self) -> bool:
        """Return True when both scaler and model are loaded and valid."""
        return self.model is not None and self.scaler is not None and self.load_error is None

    def reset_state(self):
        """Reset inference counters and sequence buffer for a new dataset."""
        print("[RESET] Resetting inference engine state for new dataset...")
        self.buffer.clear()
        self.previous_sensor_states = {f: "NORMAL" for f in FEATURES}
        self.anomaly_count_total = 0
        self.anomaly_count_last_hour = 0
        self.anomaly_timestamps = []
        self.sensor_anomaly_counts = {f: 0 for f in FEATURES}
        print("[RESET] All anomaly counters reset to 0")

    def get_memory_usage(self) -> float:
        """Approximate RSS memory usage of the current process in MB."""
        if not PSUTIL_AVAILABLE:
            return 0.0
        process = psutil.Process(os.getpid())
        return round(process.memory_info().rss / (1024 * 1024), 2)

    def _attribute_sensors(self, z_scores: np.ndarray, is_anomaly: bool) -> dict:
        """
        Determine per-sensor states deterministically from standardized z-scores
        when the IsolationForest flags an anomaly.
        """
        states = {f: "NORMAL" for f in self.FEATURES}
        if not is_anomaly:
            return states

        abs_z = np.abs(z_scores)
        flagged_any = False
        for idx, feature in enumerate(self.FEATURES):
            if abs_z[idx] >= Z_SCORE_SENSOR_THRESHOLD:
                states[feature] = "ANOMALY"
                flagged_any = True

        # For multivariate anomalies where no individual z-score >= 3.0,
        # attribute to the largest standardized deviation(s).
        if not flagged_any:
            top_idx = int(np.argmax(abs_z))
            states[self.FEATURES[top_idx]] = "ANOMALY"

        return states

    def _scale_matrix(self, rows: list) -> np.ndarray:
        """
        Convert a list of sensor dictionaries into a StandardScaler-normalized
        numpy matrix ordered by self.scaler_features without DataFrame overhead.
        """
        raw = np.array(
            [[float(row[f]) for f in self.scaler_features] for row in rows],
            dtype=np.float64,
        )
        if hasattr(self.scaler, 'mean_') and hasattr(self.scaler, 'scale_'):
            scale = np.where(self.scaler.scale_ == 0, 1.0, self.scaler.scale_)
            return (raw - self.scaler.mean_) / scale
        input_df = pd.DataFrame(raw, columns=self.scaler_features)
        return self.scaler.transform(input_df)

    def _update_tracking(self, current_sensor_states: dict, is_anomaly: bool, now_ts: float):
        """Update per-sensor transition counts and global anomaly totals."""
        for f in self.FEATURES:
            state = current_sensor_states[f]
            if state == "ANOMALY" and self.previous_sensor_states[f] == "NORMAL":
                self.sensor_anomaly_counts[f] += 1
            self.previous_sensor_states[f] = state

        if is_anomaly:
            self.anomaly_count_total += 1
            self.anomaly_timestamps.append(now_ts)

    def run_inference_batch(self, sensor_rows: list) -> dict:
        """
        Run genuine vectorized ML inference on a batch of sensor readings,
        updating stateful counters sequentially across every row in the batch.
        Returns the inference result for the final row in the batch.
        """
        if not self.is_ready():
            raise RuntimeError(self.load_error or "ML model or scaler is not loaded.")

        if not sensor_rows:
            raise ValueError("sensor_rows must not be empty")

        for row in sensor_rows:
            missing_features = [f for f in self.FEATURES if f not in row]
            if missing_features:
                raise ValueError(f"Missing sensor features in input row: {', '.join(missing_features)}")

        start_time = time.time()

        if self.model_type == "LSTMAutoencoder":
            result = None
            for row in sensor_rows:
                result = self.run_inference(row)
            return result

        scaled_matrix = self._scale_matrix(sensor_rows)
        # IsolationForest.predict(X) is strictly (decision_function(X) < 0 -> -1 else 1).
        # Calling decision_function once avoids traversing all trees twice per batch.
        decision_scores = self.model.decision_function(scaled_matrix)
        feature_pos = {feat: idx for idx, feat in enumerate(self.scaler_features)}
        feature_indices = [feature_pos[f] for f in self.FEATURES]

        now_ts = time.time()
        last_is_anomaly = False
        last_decision_score = 0.0
        last_recon_loss = 0.0
        last_sensor_states = dict(self.previous_sensor_states)

        for row_idx in range(len(sensor_rows)):
            decision_score = float(decision_scores[row_idx])
            is_anomaly = decision_score < 0.0
            recon_loss = max(0.0, -decision_score)
            ordered_z = scaled_matrix[row_idx, feature_indices]
            current_sensor_states = self._attribute_sensors(ordered_z, is_anomaly)

            self._update_tracking(current_sensor_states, is_anomaly, now_ts)

            last_is_anomaly = is_anomaly
            last_decision_score = decision_score
            last_recon_loss = recon_loss
            last_sensor_states = current_sensor_states

        one_hour_ago = now_ts - 3600
        self.anomaly_timestamps = [t for t in self.anomaly_timestamps if t > one_hour_ago]
        self.anomaly_count_last_hour = len(self.anomaly_timestamps)

        latency = (time.time() - start_time) * 1000

        return {
            "status": "ANOMALY" if last_is_anomaly else "NORMAL",
            "reconstruction_loss": round(float(last_recon_loss), 5),
            "decision_score": round(float(last_decision_score), 5),
            "threshold": round(float(self.threshold), 5),
            "latency_ms": round(latency, 2),
            "memory_mb": self.get_memory_usage(),
            "is_anomaly": last_is_anomaly,
            "model_type": self.model_type,
            "sensor_states": last_sensor_states,
            "sensor_anomaly_counts": dict(self.sensor_anomaly_counts),
            "total_anomalies": self.anomaly_count_total,
            "recent_anomalies": self.anomaly_count_last_hour,
        }

    def run_inference(self, sensor_row: dict) -> dict:
        """
        Run genuine ML inference on one sensor reading.
        Raises RuntimeError if required model/scaler artifacts are unavailable.
        """
        if not self.is_ready():
            raise RuntimeError(self.load_error or "ML model or scaler is not loaded.")

        missing_features = [f for f in self.FEATURES if f not in sensor_row]
        if missing_features:
            raise ValueError(f"Missing sensor features in input row: {', '.join(missing_features)}")

        if self.model_type != "LSTMAutoencoder":
            return self.run_inference_batch([sensor_row])

        start_time = time.time()
        scaled_array = self._scale_matrix([sensor_row])

        self.buffer.append(scaled_array[0])
        if len(self.buffer) < WINDOW_SIZE:
            latency = (time.time() - start_time) * 1000
            return {
                "status": "LEARNING",
                "reconstruction_loss": 0.0,
                "decision_score": 0.0,
                "threshold": round(float(self.threshold), 5),
                "latency_ms": round(latency, 2),
                "memory_mb": self.get_memory_usage(),
                "is_anomaly": False,
                "model_type": self.model_type,
                "sensor_states": dict(self.previous_sensor_states),
                "sensor_anomaly_counts": dict(self.sensor_anomaly_counts),
                "total_anomalies": self.anomaly_count_total,
                "recent_anomalies": self.anomaly_count_last_hour,
            }

        window = np.array(self.buffer).reshape(1, WINDOW_SIZE, len(self.FEATURES))
        reconstructed = self.model.predict(window, verbose=0)
        diff = np.abs(reconstructed - window)
        recon_loss = float(np.mean(diff))
        is_anomaly = recon_loss > self.threshold
        decision_score = float(self.threshold - recon_loss)
        sensor_contribs = np.mean(diff, axis=(0, 1))
        current_sensor_states = {
            self.FEATURES[i]: (
                "ANOMALY" if sensor_contribs[i] > (self.threshold / len(self.FEATURES)) * 1.5 else "NORMAL"
            )
            for i in range(len(self.FEATURES))
        }

        now_ts = time.time()
        self._update_tracking(current_sensor_states, is_anomaly, now_ts)
        one_hour_ago = now_ts - 3600
        self.anomaly_timestamps = [t for t in self.anomaly_timestamps if t > one_hour_ago]
        self.anomaly_count_last_hour = len(self.anomaly_timestamps)

        latency = (time.time() - start_time) * 1000

        return {
            "status": "ANOMALY" if is_anomaly else "NORMAL",
            "reconstruction_loss": round(float(recon_loss), 5),
            "decision_score": round(float(decision_score), 5),
            "threshold": round(float(self.threshold), 5),
            "latency_ms": round(latency, 2),
            "memory_mb": self.get_memory_usage(),
            "is_anomaly": is_anomaly,
            "model_type": self.model_type,
            "sensor_states": current_sensor_states,
            "sensor_anomaly_counts": dict(self.sensor_anomaly_counts),
            "total_anomalies": self.anomaly_count_total,
            "recent_anomalies": self.anomaly_count_last_hour,
        }


# Global instance for API access
engine = AnomalyInferenceEngine()
