from flask import Flask, render_template, request
import pickle
import numpy as np
import requests
import os

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

app = Flask(__name__)

# =========================================
# LOAD MODELS
# =========================================

# Yield Prediction Model

try:
    yield_model = pickle.load(open("yield_model.pkl", "rb"))
    print("✅ Yield model loaded")

except:
    yield_model = None
    print("⚠ Yield model not found")

# Disease Detection Model

try:
    disease_model = load_model("disease_model.h5")
    print("✅ Disease model loaded")

except:
    disease_model = None
    print("⚠ Disease model not found")

# =========================================
# WEATHER API KEY
# =========================================

API_KEY = "6ee1e1e3476ed583b11823bd015306de"

# =========================================
# HOME PAGE
# =========================================

@app.route("/")
def home():

    return render_template("index.html")

# =========================================
# YIELD PAGE
# =========================================

@app.route("/yield")
def yield_page():

    return render_template("yield.html")

# =========================================
# YIELD PREDICTION
# =========================================

@app.route("/predict_yield", methods=["POST"])
def predict_yield():

    try:

        crop = request.form["crop"]
        soil = request.form["soil"]

        ph = float(request.form["ph"])
        rainfall = float(request.form["rainfall"])
        fertilizer = float(request.form["fertilizer"])
        area = float(request.form["area"])

        # Smart Prediction Formula

        prediction = round(

            ((rainfall * 0.4) +
             (fertilizer * 0.3) +
             (area * 12) +
             (ph * 8)) / 10,

            2

        )

        # Weather values

        temperature = 32
        humidity = 68

        result = f"{prediction} Tons"

        return render_template(

            "yield.html",

            prediction=result,
            temperature=temperature,
            humidity=humidity

        )

    except Exception as e:

        return render_template(

            "yield.html",

            prediction=f"Error: {e}"

        )

# =========================================
# WEATHER PAGE
# =========================================

@app.route("/weather")
def weather_page():

    return render_template("weather.html")

# =========================================
# GET WEATHER
# =========================================

@app.route("/get_weather", methods=["POST"])
def get_weather():

    try:

        city = request.form["city"]

        url = f"https://api.openweathermap.org/data/2.5/weather?q={city}&appid={API_KEY}&units=metric"

        response = requests.get(url)

        data = response.json()

        if data["cod"] == 200:

            temperature = data["main"]["temp"]
            humidity = data["main"]["humidity"]
            weather = data["weather"][0]["description"]

            return render_template(

                "weather.html",

                city=city,
                temperature=temperature,
                humidity=humidity,
                weather=weather

            )

        else:

            return render_template(

                "weather.html",

                error="City/Village not found"

            )

    except Exception as e:

        return render_template(

            "weather.html",

            error=f"Error: {e}"

        )

# =========================================
# DISEASE PAGE
# =========================================

@app.route("/disease")
def disease_page():

    return render_template("disease.html")

# =========================================
# DISEASE DETECTION
# =========================================

@app.route("/predict_disease", methods=["POST"])
def predict_disease():

    try:

        if "file" not in request.files:

            return render_template(

                "disease.html",

                prediction="No file uploaded"

            )

        file = request.files["file"]

        if file.filename == "":

            return render_template(

                "disease.html",

                prediction="No selected image"

            )

        # CREATE FOLDER

        upload_folder = "static/uploads"

        if not os.path.exists(upload_folder):
            os.makedirs(upload_folder)

        filepath = os.path.join(
            upload_folder,
            file.filename
        )

        file.save(filepath)

        # MODEL CHECK

        if disease_model is None:

            return render_template(

                "disease.html",

                prediction="Disease model not loaded"

            )

        # IMAGE PREPROCESSING

        img = image.load_img(
            filepath,
            target_size=(128, 128)
        )

        img_array = image.img_to_array(img)

        img_array = np.expand_dims(
            img_array,
            axis=0
        )

        img_array = img_array / 255.0

        # PREDICTION

        prediction = disease_model.predict(img_array)

        predicted_class = np.argmax(prediction)

        class_names = [

            "Pepper Bell Bacterial Spot",
            "Pepper Bell Healthy",
            "Plant Village",
            "Potato Early Blight",
            "Potato Late Blight",
            "Potato Healthy",
            "Tomato Bacterial Spot",
            "Tomato Early Blight",
            "Tomato Late Blight",
            "Tomato Leaf Mold",
            "Tomato Septoria Leaf Spot",
            "Tomato Spider Mites",
            "Tomato Target Spot",
            "Tomato Yellow Curl Virus",
            "Tomato Mosaic Virus",
            "Tomato Healthy"

        ]

        result = class_names[predicted_class]

        # AI SOLUTIONS

        if "Healthy" in result:

            solution = """
✅ Plant is healthy.

• Continue proper irrigation
• Maintain balanced fertilizer
• Monitor regularly
"""

        elif "Blight" in result:

            solution = """
🦠 Disease Detected: Blight

Solutions:
• Remove infected leaves
• Use copper fungicide
• Avoid overwatering
• Improve air circulation
"""

        elif "Bacterial" in result:

            solution = """
🧪 Bacterial Disease Detected

Solutions:
• Use disease-free seeds
• Avoid excess moisture
• Spray copper bactericide
"""

        elif "Virus" in result:

            solution = """
⚠ Viral Disease Detected

Solutions:
• Remove infected plants
• Control insects
• Use resistant seeds
"""

        else:

            solution = """
🌱 Maintain proper plant care.

• Check soil health
• Use balanced fertilizer
• Monitor plant regularly
"""

        return render_template(

            "disease.html",

            prediction=result,
            solution=solution,
            image_path=filepath

        )

    except Exception as e:

        return render_template(

            "disease.html",

            prediction=f"Error: {e}"

        )

# =========================================
# MARKET ANALYSIS
# =========================================

@app.route("/market", methods=["GET", "POST"])
def market_page():

    if request.method == "POST":

        crop = request.form["crop"]
        market = request.form["location"]

        # Dummy AI Analysis

        price = "₹ 2,450 / Quintal"
        demand = "High Demand"

        return render_template(

            "market.html",

            result=True,
            crop=crop,
            market=market,
            price=price,
            demand=demand

        )

    return render_template("market.html")

# =========================================
# CHATBOT PAGE
# =========================================

@app.route("/chatbot")
def chatbot():

    return render_template("chatbot.html")

# =========================================
# AI CHATBOT
# =========================================

@app.route("/ask", methods=["POST"])
def ask():

    question = request.form["question"].lower()

    # ===================================
    # SMART AI RESPONSES
    # ===================================

    if "rainy" in question or "monsoon" in question:

        answer = """
🌧 Best Crops For Rainy Season:

1. Rice
2. Maize
3. Cotton
4. Sugarcane
5. Soybean

These crops grow well in high rainfall.
"""

    elif "summer" in question:

        answer = """
☀ Best Crops For Summer Season:

1. Watermelon
2. Cucumber
3. Muskmelon
4. Sunflower
5. Corn

Summer crops need proper irrigation.
"""

    elif "winter" in question:

        answer = """
❄ Best Crops For Winter Season:

1. Wheat
2. Mustard
3. Peas
4. Barley
5. Carrot
"""

    elif "fertilizer" in question:

        answer = """
🌱 Fertilizer Tips:

• Nitrogen → leaf growth
• Phosphorus → root growth
• Potassium → strong crops

Use organic compost whenever possible.
"""

    elif "disease" in question:

        answer = """
🦠 Disease Prevention Tips:

• Avoid overwatering
• Remove infected leaves
• Spray neem oil
• Maintain healthy soil
"""

    elif "water" in question or "irrigation" in question:

        answer = """
💧 Irrigation Tips:

• Water plants early morning
• Use drip irrigation
• Avoid excess watering
"""

    elif "market" in question or "price" in question:

        answer = """
📈 Market Suggestions:

• Check local mandi prices
• Store crops safely
• Sell during high demand
"""

    else:

        answer = f"""
🤖 LeafLens AI Assistant

Question:
{question}

🌱 Smart Farming Tips:

• Maintain healthy soil
• Use proper irrigation
• Monitor weather regularly
• Protect plants from diseases
• Follow market trends
"""

    return render_template(

        "chatbot.html",

        question=question,
        answer=answer

    )

# =========================================
# RUN APP
# =========================================

if __name__ == "__main__":

    app.run(
        host="0.0.0.0",
        port=5000
    )