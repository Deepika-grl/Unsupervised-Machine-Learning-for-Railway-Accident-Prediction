from flask import Flask, request, jsonify, render_template
from predict import predict_cluster
from count_from_dataset import get_dataset_counts
import pandas as pd
from collections import Counter   # ✅ Needed for accident patterns
from wordcloud import WordCloud
import matplotlib.pyplot as plt
from io import BytesIO
from flask import send_file


app = Flask(__name__)

DATASET_PATH = "data.csv"

# 🏠 HOME PAGE (NEW)
@app.route("/", methods=["GET"])
def home():
    return render_template("home.html")

# 📊 DASHBOARD PAGE (Your current robot.html)
@app.route("/dashboard", methods=["GET"])
def dashboard():
    return render_template("robot.html")

@app.route("/frontend")
def frontend_flow():
    return render_template("frontend.html")

@app.route("/backend")
def backend_flow():
    return render_template("backend.html")

@app.route("/dataflow")
def data_flow():
    return render_template("dataflow.html")

@app.route("/architecture")
def architecture():
    return render_template("architecture.html")


# 🔍 Fetch contextual info from new dataset columns
def get_context_info(user_text):
    try:
        df = pd.read_csv(DATASET_PATH)

        matches = df[
            df["Hazardous Event Description"]
            .str.contains(user_text, case=False, na=False)
        ]

        if matches.empty:
            return {}

        row = matches.iloc[0]

        return {
            "day_of_week": row.get("Day of Week", "N/A"),
            "time_of_day": row.get("Time of Day", "N/A"),
            "age_band": row.get("Age Band", "N/A"),
            "environment": row.get("Physical Environment", "N/A")
        }

    except Exception:
        return {}

# 🧠 Prediction API
@app.route("/predict", methods=["POST"])
def predict():
    text = request.form.get("text", "")

    if text.strip() == "":
        return jsonify({"error": "No input given"})

    result = predict_cluster(text)

    if "error" in result:
        return jsonify(result)

    # 🔗 Add dataset context
    context = get_context_info(text)
    result.update(context)

    return jsonify(result)

# 📊 DATASET COUNTS API
@app.route("/dataset-counts", methods=["GET"])
def dataset_counts():
    counts = get_dataset_counts()
    return jsonify(counts)

# 📅⏰ ACCIDENT PATTERN API
@app.route("/accident-patterns", methods=["GET"])
def accident_patterns():
    try:
        df = pd.read_csv(DATASET_PATH)

        # Count accidents by Day of Week
        week_counts = Counter(df["Day of Week"].dropna())

        # Count accidents by Time of Day
        time_counts = Counter(df["Time of Day"].dropna())

        return jsonify({
            "week": dict(week_counts),
            "time": dict(time_counts)
        })

    except Exception as e:
        return jsonify({
            "week": {},
            "time": {},
            "error": str(e)
        })

# ✅ Health Check
@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "Backend running successfully"})
# 📊 VISUAL ANALYSIS DECK (WordCloud Generated from Dataset)
@app.route("/generate-visual-deck")
def generate_visual_deck():
    try:
        df = pd.read_csv(DATASET_PATH)

        # Combine important text columns
        text_data = " ".join(
            df["Hazardous Event Description"].dropna().astype(str)
        )

        # Create WordCloud
        wordcloud = WordCloud(
            width=1200,
            height=600,
            background_color=None,      # transparent background
            mode="RGBA",                # allow transparency
            colormap="plasma",          # 🔥 multi-color effect
            max_words=150
        ).generate(text_data)

        # Save to memory
        img_io = BytesIO()
        wordcloud.to_image().save(img_io, format='PNG')
        img_io.seek(0)

        return send_file(img_io, mimetype='image/png')

    except Exception as e:
        return {"error": str(e)}




@app.route("/add-record", methods=["POST"])
def add_record():
    try:
        data = request.get_json()

        new_row = {
            "Hazardous Event Description": data["description"],
            "Day of Week": data["day"],
            "Time of Day": data["time"],
            "Age Band": data["age"],
            "Physical Environment": data["environment"]
        }

        df = pd.read_csv(DATASET_PATH)
        df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
        df.to_csv(DATASET_PATH, index=False)

        return jsonify({"message": "Record added successfully!"})

    except Exception as e:
        return jsonify({"message": str(e)})
if __name__ == "__main__":
    app.run(debug=True)

