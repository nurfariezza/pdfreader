from flask import Flask, render_template, request
import easyocr
import numpy as np
from pdf2image import convert_from_path
import editdistance
import os
import chardet

app = Flask(__name__)

# Initialize EasyOCR reader
reader = easyocr.Reader(['en'])  # add other languages if needed

UPLOAD_FOLDER = "/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

def cer(ocr_text, ground_truth):
    """Character Error Rate"""
    return editdistance.eval(ocr_text, ground_truth) / max(1, len(ground_truth))

def wer(ocr_text, ground_truth):
    """Word Error Rate"""
    ocr_words = ocr_text.split()
    gt_words = ground_truth.split()
    return editdistance.eval(ocr_words, gt_words) / max(1, len(gt_words))

@app.route("/", methods=["GET", "POST"])
def index():
    ocr_text = ""
    cer_score = None
    wer_score = None

    if request.method == "POST":
        pdf_file = request.files.get("pdf_file")
        gt_file = request.files.get("gt_file")

        if pdf_file:
            pdf_path = os.path.join(UPLOAD_FOLDER, pdf_file.filename)
            pdf_file.save(pdf_path)

            # Convert PDF -> Images
            images = convert_from_path(pdf_path)

            # Extract text with EasyOCR
            extracted_text = ""
            for i, img in enumerate(images):
                img_np = np.array(img)
                results = reader.readtext(img_np)
                extracted_text += f"\n--- Page {i+1} ---\n"
                for detection in results:
                    extracted_text += detection[1] + " "
            ocr_text = extracted_text.strip()

            # If ground truth file is provided → calculate accuracy
            if gt_file:
                gt_path = os.path.join(UPLOAD_FOLDER, gt_file.filename)
                gt_file.save(gt_path)

                with open(gt_path, "rb") as f:  # read as raw bytes
                    file_bytes = f.read()
                    encoding = chardet.detect(file_bytes)["encoding"] or "utf-8"
                    ground_truth = file_bytes.decode(encoding, errors="ignore").strip()

                
                cer_score = cer(ocr_text, ground_truth)
                wer_score = wer(ocr_text, ground_truth)

    return render_template("index.html", ocr_text=ocr_text, cer=cer_score, wer=wer_score)

if __name__ == "__main__":
    app.run(debug=True)
