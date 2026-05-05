from flask import Flask, render_template, request, jsonify, send_from_directory, url_for, session
from flask_cors import CORS
import os, json, uuid, traceback, logging
from datetime import datetime
from werkzeug.utils import secure_filename
import numpy as np
import cv2

# ----------------- CUSTOM MODULES -----------------
from utils.pdf_parser import extract_blood_values_from_pdf
from utils.image_processing import preprocess_histopathology_image, enhance_contrast
from utils.gradcam_generator import generate_gradcam_visualization
from models.blood_model import BloodTestAnalyzer
from models.image_model import BreastCancerAnalyzer
from models.fusion_model import MultiModalFusion
from config import Config

# ----------------- SAFE JSON -----------------
def safe_json(data):
    if data is None: return None
    if isinstance(data, (bool, int, str)): return data
    if isinstance(data, float):
        if np.isnan(data) or np.isinf(data): return None
        return data
    if isinstance(data, np.generic): return data.item()
    if isinstance(data, dict): return {safe_json(k): safe_json(v) for k, v in data.items()}
    if isinstance(data, (list, tuple)): return [safe_json(x) for x in data]
    try:
        json.dumps(data)
        return data
    except:
        return str(data)

# ----------------- APP INIT -----------------
app = Flask(__name__)
app.config.from_object(Config)
CORS(app)
app.secret_key = "strong-secret-key"
logging.basicConfig(level=logging.INFO)

blood_analyzer = BloodTestAnalyzer()
image_analyzer = BreastCancerAnalyzer()
fusion_model = MultiModalFusion()

all_results = {}

# ----------------- FOLDERS -----------------
os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)
os.makedirs(os.path.join(app.config["UPLOAD_FOLDER"], "pdfs"), exist_ok=True)
os.makedirs(os.path.join(app.config["UPLOAD_FOLDER"], "images"), exist_ok=True)
os.makedirs(os.path.join(app.config["UPLOAD_FOLDER"], "processed"), exist_ok=True)
os.makedirs(os.path.join("static", "uploads", "processed"), exist_ok=True)

# ----------------- ROUTES -----------------

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/upload")
def upload_page():
    session.clear()
    session["session_id"] = str(uuid.uuid4())
    return render_template("upload.html", session_id=session["session_id"])

@app.route("/uploads/<path:filename>")
def serve_upload(filename):
    return send_from_directory(app.config["UPLOAD_FOLDER"], filename)

# ----------------- PDF UPLOAD -----------------

@app.route("/api/upload_pdf", methods=["POST"])
def upload_pdf():
    try:
        file = request.files.get("pdf_file")
        if not file or file.filename == "":
            return jsonify({"error": "No PDF selected"}), 400

        session_id = session.get("session_id", "unknown")
        name = secure_filename(file.filename)
        fname = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{session_id}_{name}"
        path = os.path.join(app.config["UPLOAD_FOLDER"], "pdfs", fname)
        file.save(path)

        extracted = extract_blood_values_from_pdf(path)
        session["blood_values_from_pdf"] = extracted

        return jsonify({"success": True, "extracted_values": extracted})

    except Exception as e:
        app.logger.error(e)
        return jsonify({"error": "PDF processing failed"}), 500

# ----------------- IMAGE UPLOAD -----------------

@app.route("/api/upload_image", methods=["POST"])
def upload_image():
    try:
        file = request.files.get("image_file")
        if not file or file.filename == "":
            return jsonify({"error": "No image selected"}), 400

        session_id = session.get("session_id", "unknown")
        name = secure_filename(file.filename)
        fname = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{session_id}_{name}"
        path = os.path.join(app.config["UPLOAD_FOLDER"], "images", fname)
        file.save(path)

        path = enhance_contrast(path)
        valid, msg = preprocess_histopathology_image(path, validate_only=True)

        if not valid:
            os.remove(path)
            return jsonify({"error": msg}), 400

        session["image_path"] = path
        return jsonify({"success": True})

    except Exception as e:
        app.logger.error(e)
        return jsonify({"error": "Image upload failed"}), 500

# ----------------- ANALYZE -----------------

@app.route("/api/analyze", methods=["POST"])
def analyze():
    try:
        data = request.get_json() or {}
        session_id = session.get("session_id")

        image_path = session.get("image_path")
        blood_values = session.get("blood_values_from_pdf", {}).get("extracted_values", {})

        if data.get("manual_blood_values"):
            blood_values.update(data["manual_blood_values"])

        results = {
            "session_id": session_id,
            "timestamp": datetime.now().isoformat()
        }

        # ---- BLOOD ----
        if blood_values:
            results["blood_analysis"] = blood_analyzer.analyze(blood_values)

        # ---- IMAGE ----
        if image_path:
            results["image_analysis"] = image_analyzer.analyze(image_path)

            try:
                gradcam_path = generate_gradcam_visualization(
                    image_path=image_path,
                    model=image_analyzer.model,
                    session_id=session_id
                )
                results["gradcam_visualization"] = gradcam_path
            except:
                results["gradcam_visualization"] = None

        # ---- FUSION (ALWAYS RUN) ----
        results["fusion_analysis"] = fusion_model.fuse_predictions(
            results.get("blood_analysis"),
            results.get("image_analysis"),
            blood_values,
            image_path
        )

        results["recommendations"] = generate_medical_recommendations(results)

        session["results"] = results
        all_results[session_id] = results

        return jsonify({"success": True, "results": safe_json(results)})

    except Exception as e:
        app.logger.error(traceback.format_exc())
        return jsonify({"error": "Analysis failed"}), 500

# ----------------- RESULTS -----------------

@app.route("/results/<session_id>")
def results_page(session_id):
    return render_template("results.html", session_id=session_id)

@app.route("/api/results/<session_id>")
def get_results(session_id):
    res = all_results.get(session_id)
    if not res:
        return jsonify({"error": "No results found"}), 404
    return jsonify({"success": True, "results": safe_json(res)})

# ----------------- RECOMMENDATIONS -----------------

def generate_medical_recommendations(results):

    fusion = results.get("fusion_analysis", {})
    prob = fusion.get("final_probability")

    rec = {
        "risk_level": "Unknown",
        "confidence": prob or 0,
        "primary_recommendation": "Consult physician.",
        "additional_recommendations": [],
        "follow_up_timeline": "As advised",
        "specialist_referral": False
    }

    if prob is None:
        return rec

    if prob >= 0.7:
        rec["risk_level"] = "High"
        rec["primary_recommendation"] = "Urgent oncology consultation."
        rec["specialist_referral"] = True
    elif prob >= 0.5:
        rec["risk_level"] = "Moderate"
        rec["primary_recommendation"] = "Further diagnostic testing recommended."
    elif prob >= 0.3:
        rec["risk_level"] = "Low-Moderate"
        rec["primary_recommendation"] = "Clinical review advised."
    else:
        rec["risk_level"] = "Low"
        rec["primary_recommendation"] = "Routine monitoring."

    return rec

# ----------------- RUN -----------------

if __name__ == "__main__":
    app.run(debug=True)
