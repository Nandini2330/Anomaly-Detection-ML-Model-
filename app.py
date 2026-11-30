"""
Advanced Anomaly Detection for Industrial Pumps
Phase 3: Backend API Layer (Flask)

Exposes REST endpoints for the industrial dashboard and runs real-time
ML inference on historical/uploaded pump sensor CSV datasets.
"""

from datetime import datetime
import os
import tempfile
from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS
import pandas as pd
from werkzeug.utils import secure_filename

from inference_engine import engine

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

app = Flask(__name__, static_folder=BASE_DIR)

# Configure CORS from CORS_ORIGINS env var (comma-separated) or allow all origins
raw_cors_origins = os.environ.get('CORS_ORIGINS', '*').strip()
if raw_cors_origins == '*' or not raw_cors_origins:
    cors_origins = '*'
else:
    cors_origins = [origin.strip() for origin in raw_cors_origins.split(',') if origin.strip()]

CORS(app, resources={r"/api/*": {"origins": cors_origins}})

# File upload configuration (uses temp directory compatible with Render/cloud filesystems)
DEFAULT_UPLOAD_DIR = os.path.join(tempfile.gettempdir(), 'pump_anomaly_uploads')
UPLOAD_FOLDER = os.environ.get('UPLOAD_FOLDER', DEFAULT_UPLOAD_DIR)
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
ALLOWED_EXTENSIONS = {'csv'}
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024  # 50MB max file size

REQUIRED_SENSOR_COLUMNS = [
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

# --- Data Ingestion Layer ---
DEFAULT_DATA_ENV = os.environ.get('DATA_FILE', 'pump_sensor_data_2000_anomaly.csv')
DATA_FILE = DEFAULT_DATA_ENV if os.path.isabs(DEFAULT_DATA_ENV) else os.path.join(BASE_DIR, DEFAULT_DATA_ENV)

df = pd.DataFrame()
DATA_RECORDS = []
CURRENT_RECORD_INDEX = 0
DATASET_LOAD_ERROR = None
ALERTS_STORE = []

DATASET_METADATA = {
    "filename": os.path.basename(DATA_FILE),
    "filepath": DATA_FILE,
    "total_records": 0,
    "upload_time": None,
    "last_processed_time": None,
    "columns": [],
}


def _initial_inference_state():
    return {
        "status": "INITIALIZING",
        "sensor_values": {},
        "reconstruction_loss": 0.0,
        "decision_score": 0.0,
        "latency_ms": 0.0,
        "memory_mb": engine.get_memory_usage(),
        "total_anomalies": 0,
        "recent_anomalies": 0,
        "sensor_states": {f: "NORMAL" for f in engine.FEATURES},
        "sensor_anomaly_counts": {f: 0 for f in engine.FEATURES},
        "timestamp": None,
        "threshold": engine.threshold,
        "is_anomaly": False,
        "model_type": engine.model_type,
    }


LATEST_INFERENCE_RESULT = _initial_inference_state()


def allowed_file(filename: str) -> bool:
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def reload_data_from_file(filepath: str) -> int:
    """Load and validate CSV dataset from an explicit file path and reset state."""
    global DATA_FILE, df, DATA_RECORDS, CURRENT_RECORD_INDEX
    global LATEST_INFERENCE_RESULT, DATASET_METADATA, DATASET_LOAD_ERROR

    resolved_path = filepath if os.path.isabs(filepath) else os.path.join(BASE_DIR, filepath)
    print(f"[DATA] Loading dataset from {resolved_path}...")

    if not os.path.exists(resolved_path):
        raise FileNotFoundError(f"Dataset file not found: {resolved_path}")

    loaded_df = pd.read_csv(resolved_path)

    missing_columns = [col for col in REQUIRED_SENSOR_COLUMNS if col not in loaded_df.columns]
    if missing_columns:
        raise ValueError(f"Missing required columns: {', '.join(missing_columns)}")

    if len(loaded_df) == 0:
        raise ValueError("Dataset CSV is empty (0 records).")

    DATA_FILE = resolved_path
    df = loaded_df
    DATA_RECORDS = df.to_dict('records')
    CURRENT_RECORD_INDEX = 0
    DATASET_LOAD_ERROR = None

    DATASET_METADATA = {
        "filename": os.path.basename(resolved_path),
        "filepath": resolved_path,
        "total_records": len(DATA_RECORDS),
        "upload_time": datetime.now().isoformat(),
        "last_processed_time": None,
        "columns": list(df.columns),
    }

    engine.reset_state()
    LATEST_INFERENCE_RESULT = _initial_inference_state()

    print(f"[SUCCESS] Data loaded: {len(DATA_RECORDS)} records from {DATASET_METADATA['filename']}")
    return len(DATA_RECORDS)


# Load default dataset at startup without silently falling back to missing files
try:
    reload_data_from_file(DATA_FILE)
except Exception as exc:
    DATASET_LOAD_ERROR = str(exc)
    print(f"[ERROR] Failed to load startup dataset ({DATA_FILE}): {DATASET_LOAD_ERROR}")


def get_next_sensor_batch(batch_size: int = 1):
    """Return up to batch_size rows in one-pass replay mode."""
    global CURRENT_RECORD_INDEX

    if CURRENT_RECORD_INDEX >= len(DATA_RECORDS):
        return []

    end_index = min(CURRENT_RECORD_INDEX + batch_size, len(DATA_RECORDS))
    rows = DATA_RECORDS[CURRENT_RECORD_INDEX:end_index]
    CURRENT_RECORD_INDEX = end_index
    return rows


def get_next_sensor_reading():
    """Return the next row in one-pass replay mode, or None when finished."""
    rows = get_next_sensor_batch(1)
    return rows[0] if rows else None


# --- API Endpoints ---

@app.route('/', methods=['GET'])
def home():
    """Serve the dashboard UI locally if present, otherwise return API status."""
    index_path = os.path.join(BASE_DIR, 'index.html')
    if os.path.exists(index_path):
        return send_from_directory(BASE_DIR, 'index.html')
    return jsonify({
        "service": "Industrial Pump Anomaly Detection API",
        "status": "running",
        "health_endpoint": "/api/health",
    })


@app.route('/api/health', methods=['GET'])
def health_check():
    """Cloud platform health check endpoint (Render / uptime probes)."""
    dataset_ok = DATASET_LOAD_ERROR is None and len(DATA_RECORDS) > 0
    model_ok = engine.is_ready()
    healthy = dataset_ok and model_ok

    payload = {
        "status": "healthy" if healthy else "degraded",
        "service": "industrial-pump-anomaly-backend",
        "dataset_loaded": dataset_ok,
        "dataset_file": DATASET_METADATA["filename"],
        "total_records": len(DATA_RECORDS),
        "current_record": CURRENT_RECORD_INDEX,
        "model_loaded": engine.model is not None,
        "scaler_loaded": engine.scaler is not None,
        "model_type": engine.model_type,
        "timestamp": datetime.now().isoformat(),
    }

    if DATASET_LOAD_ERROR:
        payload["dataset_error"] = DATASET_LOAD_ERROR
    if engine.load_error:
        payload["model_error"] = engine.load_error

    return jsonify(payload), (200 if healthy else 503)


@app.route('/api/live-data', methods=['GET'])
def get_live_data():
    """
    Simulates real-time sensor stream.
    Supports optional ?batch=N (1..100, default 1) to process multiple rows per
    poll using vectorized ML inference while keeping sequential polling fast.
    """
    global LATEST_INFERENCE_RESULT

    if DATASET_LOAD_ERROR or len(DATA_RECORDS) == 0:
        return jsonify({
            "error": DATASET_LOAD_ERROR or "No dataset loaded",
            "status": "ERROR",
        }), 503

    if not engine.is_ready():
        return jsonify({
            "error": engine.load_error or "ML inference engine is not ready",
            "status": "ERROR",
        }), 503

    try:
        batch_size = int(request.args.get('batch', 1))
    except (TypeError, ValueError):
        batch_size = 1
    batch_size = max(1, min(batch_size, 500))

    raw_rows = get_next_sensor_batch(batch_size)

    if not raw_rows:
        return jsonify({
            "status": "COMPLETED",
            "record_number": len(DATA_RECORDS),
            "total_records": len(DATA_RECORDS),
            "timestamp": datetime.now().strftime("%H:%M:%S"),
            "values": LATEST_INFERENCE_RESULT.get("sensor_values", {}),
            "reconstruction_error": LATEST_INFERENCE_RESULT.get("reconstruction_loss", 0.0),
            "decision_score": LATEST_INFERENCE_RESULT.get("decision_score", 0.0),
            "sensor_states": LATEST_INFERENCE_RESULT.get("sensor_states", {}),
            "sensor_anomaly_counts": LATEST_INFERENCE_RESULT.get("sensor_anomaly_counts", {}),
            "threshold": LATEST_INFERENCE_RESULT.get("threshold", engine.threshold),
            "total_anomalies": LATEST_INFERENCE_RESULT.get("total_anomalies", 0),
            "model_type": engine.model_type,
            "system_health": {
                "inference_latency_ms": LATEST_INFERENCE_RESULT.get("latency_ms", 0.0),
                "memory_usage_mb": LATEST_INFERENCE_RESULT.get("memory_mb", engine.get_memory_usage()),
                "data_stream": "COMPLETED",
                "model_status": "LOADED",
                "model_type": engine.model_type,
            },
        })

    inference_out = engine.run_inference_batch(raw_rows)
    last_row = raw_rows[-1]
    timestamp = datetime.now().strftime("%H:%M:%S")

    LATEST_INFERENCE_RESULT = {
        "timestamp": timestamp,
        "sensor_values": {k: last_row[k] for k in engine.FEATURES},
        **inference_out,
    }

    DATASET_METADATA["last_processed_time"] = datetime.now().isoformat()

    return jsonify({
        "timestamp": timestamp,
        "record_number": CURRENT_RECORD_INDEX,
        "total_records": len(DATA_RECORDS),
        "batch_processed": len(raw_rows),
        "values": LATEST_INFERENCE_RESULT["sensor_values"],
        "status": LATEST_INFERENCE_RESULT["status"],
        "reconstruction_error": LATEST_INFERENCE_RESULT["reconstruction_loss"],
        "decision_score": LATEST_INFERENCE_RESULT.get("decision_score", 0.0),
        "threshold": LATEST_INFERENCE_RESULT["threshold"],
        "model_type": engine.model_type,
        "sensor_states": LATEST_INFERENCE_RESULT["sensor_states"],
        "sensor_anomaly_counts": LATEST_INFERENCE_RESULT["sensor_anomaly_counts"],
        "system_health": {
            "inference_latency_ms": LATEST_INFERENCE_RESULT["latency_ms"],
            "memory_usage_mb": LATEST_INFERENCE_RESULT["memory_mb"],
            "data_stream": "ACTIVE",
            "model_status": "LOADED",
            "model_type": engine.model_type,
        },
    })


@app.route('/api/anomaly-status', methods=['GET'])
def get_anomaly_status():
    """Exposes current system state and anomaly score metrics."""
    return jsonify({
        "system_status": LATEST_INFERENCE_RESULT.get("status", "INITIALIZING"),
        "reconstruction_loss": LATEST_INFERENCE_RESULT.get("reconstruction_loss", 0.0),
        "decision_score": LATEST_INFERENCE_RESULT.get("decision_score", 0.0),
        "threshold": LATEST_INFERENCE_RESULT.get("threshold", engine.threshold),
        "is_anomaly": LATEST_INFERENCE_RESULT.get("is_anomaly", False),
        "model_type": engine.model_type,
    })


@app.route('/api/anomaly-count', methods=['GET'])
def get_anomaly_count():
    """Exposes total and recent anomaly counts."""
    return jsonify({
        "total": LATEST_INFERENCE_RESULT.get("total_anomalies", 0),
        "last_hour": LATEST_INFERENCE_RESULT.get("recent_anomalies", 0),
        "per_sensor": LATEST_INFERENCE_RESULT.get("sensor_anomaly_counts", {}),
    })


@app.route('/api/system-health', methods=['GET'])
def get_system_health():
    """Exposes performance metrics (benchmarking)."""
    return jsonify({
        "inference_latency_ms": LATEST_INFERENCE_RESULT.get("latency_ms", 0.0),
        "memory_usage_mb": LATEST_INFERENCE_RESULT.get("memory_mb", engine.get_memory_usage()),
        "data_stream": "ACTIVE" if DATASET_LOAD_ERROR is None else "ERROR",
        "model_status": "LOADED" if engine.is_ready() else "UNAVAILABLE",
        "model_type": engine.model_type,
        "dataset_loaded": DATASET_LOAD_ERROR is None,
    })


@app.route('/api/dataset-info', methods=['GET'])
def get_dataset_info():
    """Get current dataset metadata."""
    if DATASET_LOAD_ERROR:
        return jsonify({
            "error": DATASET_LOAD_ERROR,
            "filename": DATASET_METADATA["filename"],
            "total_records": 0,
            "current_record": 0,
        }), 503

    return jsonify({
        "filename": DATASET_METADATA["filename"],
        "total_records": DATASET_METADATA["total_records"],
        "upload_time": DATASET_METADATA["upload_time"],
        "last_processed_time": DATASET_METADATA["last_processed_time"],
        "current_record": CURRENT_RECORD_INDEX,
        "columns": DATASET_METADATA["columns"],
    })


@app.route('/api/admin/reload-dataset', methods=['POST'])
def reload_dataset():
    """Admin endpoint to reload the current dataset from disk."""
    try:
        filepath = DATASET_METADATA["filepath"]
        total_records = reload_data_from_file(filepath)

        return jsonify({
            "success": True,
            "message": "Dataset reloaded successfully",
            "filename": DATASET_METADATA["filename"],
            "total_records": total_records,
        }), 200
    except Exception as exc:
        print(f"[ERROR] Reload error: {exc}")
        return jsonify({"error": str(exc)}), 500


@app.route('/api/admin/upload-data', methods=['POST'])
def upload_data():
    """Admin endpoint to upload and reload a new CSV dataset."""
    try:
        if 'file' not in request.files:
            return jsonify({"error": "No file provided"}), 400

        file = request.files['file']
        if file.filename == '':
            return jsonify({"error": "No file selected"}), 400

        if not allowed_file(file.filename):
            return jsonify({"error": "Invalid file type. Only CSV files are allowed."}), 400

        filename = secure_filename(file.filename)
        if not filename:
            return jsonify({"error": "Invalid filename"}), 400

        os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        print(f"[UPLOAD] File saved to {filepath}")

        try:
            total_records = reload_data_from_file(filepath)
        except ValueError as ve:
            if os.path.exists(filepath):
                os.remove(filepath)
            return jsonify({"error": str(ve)}), 400

        return jsonify({
            "success": True,
            "message": "Dataset uploaded and loaded successfully",
            "filename": filename,
            "total_records": total_records,
            "filepath": filepath,
        }), 200
    except Exception as exc:
        print(f"[ERROR] Upload error: {exc}")
        return jsonify({"error": str(exc)}), 500


@app.route('/api/admin/reset-counters', methods=['POST'])
def reset_counters():
    """Reset anomaly counters and ML state."""
    global CURRENT_RECORD_INDEX, LATEST_INFERENCE_RESULT

    CURRENT_RECORD_INDEX = 0
    engine.reset_state()
    LATEST_INFERENCE_RESULT = _initial_inference_state()

    return jsonify({"success": True, "message": "Counters reset successfully"}), 200


@app.route('/api/v1/alerts', methods=['POST'])
def create_alert():
    """Create a monitoring alert rule from the dashboard AI Assistant."""
    payload = request.get_json(silent=True) or {}
    query = str(payload.get('query', '')).strip()
    if not query:
        return jsonify({"error": "Alert query is required"}), 400

    alert = {
        "id": len(ALERTS_STORE) + 1,
        "query": query,
        "role": payload.get('role', 'plant-engineer'),
        "created_at": payload.get('created_at', datetime.now().isoformat()),
    }
    ALERTS_STORE.append(alert)
    return jsonify({"success": True, "alert": alert}), 201


# --- Static File Serving ---
@app.route('/<path:path>', methods=['GET'])
def serve_static(path):
    if path.startswith('api/'):
        return jsonify({"error": f"Endpoint '/{path}' not found"}), 404
    return send_from_directory(BASE_DIR, path)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5003))
    print("--- End-to-End Anomaly Detection Backend Active ---")
    print(f"Listening on http://0.0.0.0:{port}")
    print("API Endpoints available:")
    print(" - GET  /api/health")
    print(" - GET  /api/live-data")
    print(" - GET  /api/anomaly-status")
    print(" - GET  /api/anomaly-count")
    print(" - GET  /api/system-health")
    print(" - GET  /api/dataset-info")
    print(" - POST /api/admin/reload-dataset")
    print(" - POST /api/admin/upload-data")
    print(" - POST /api/admin/reset-counters")
    print(" - POST /api/v1/alerts")
    app.run(host='0.0.0.0', port=port, debug=False)
