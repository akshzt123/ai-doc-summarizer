from flask import Flask, request, jsonify, render_template
from rag_pipeline import RAGEngine
import os

app = Flask(__name__)
rag = RAGEngine()

UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/upload", methods=["POST"])
def upload():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "No file selected"}), 400

    filepath = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(filepath)
    rag.add_document(filepath)

    return jsonify({"ok": True, "message": f"Uploaded and processed {file.filename}"})


@app.route("/ask", methods=["POST"])
def ask():
    data = request.get_json()
    question = data.get("question", "")
    if not question:
        return jsonify({"error": "No question provided"}), 400

    answer = rag.answer_question(question)
    return jsonify({"ok": True, "answer": answer})


@app.route("/summarize", methods=["POST"])
def summarize():
    summary = rag.summarize_documents()
    return jsonify({"ok": True, "summary": summary})


if __name__ == "__main__":
    app.run(debug=True)
