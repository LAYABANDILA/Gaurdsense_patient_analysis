# app.py
from flask import Flask, render_template, request, url_for
import os, shutil
from process_video import process_video_file

app = Flask(__name__)
UPLOAD_FOLDER = "uploads"
STATIC_FOLDER = "static"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(STATIC_FOLDER, exist_ok=True)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/upload", methods=["POST"])
def upload():
    if "video" not in request.files:
        return "No video file uploaded", 400

    file = request.files["video"]
    if file.filename == "":
        return "Empty filename", 400

    video_path = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(video_path)
    print("DEBUG: saved upload to", video_path)

    summary = process_video_file(video_path, annotated_out=True)

    # Annotated path should already be inside static/ (process_video writes it)
    annotated_src = summary.get("annotated_path")
    if annotated_src and os.path.exists(annotated_src):
        annotated_basename = os.path.basename(annotated_src)
        summary["annotated_filename"] = annotated_basename
        print("DEBUG: annotated available as", annotated_basename)
    else:
        summary["annotated_filename"] = None
        print("DEBUG: no annotated file produced")

    return render_template("result.html", summary=summary)


if __name__ == "__main__":
    app.run(debug=True)
