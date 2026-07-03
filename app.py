from flask import Flask, render_template, request, jsonify
import os
import pickle
import numpy as np
import requests

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

app = Flask(__name__)

# ===========================================
# CONFIG
# ===========================================

UPLOAD_FOLDER = "static/uploads"

if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

# Weather API
API_KEY = "6ee1e1e3476ed583b11823bd015306de"

# ===========================================
# LOAD ML MODELS
# ===========================================

yield_model = None
disease_model = None

try:
    yield_model = pickle.load(open("yield_model.pkl", "rb"))
    print("✅ Yield model loaded")
except Exception as e:
    print("⚠ Yield model not found:", e)

try:
    disease_model = load_model("disease_model.h5")
    print("✅ Disease model loaded")
except Exception as e:
    print("⚠ Disease model not found:", e)

# ===========================================
# HOME
# ===========================================

@app.route("/")
def home():
    return render_template("index.html")

# ===========================================
# GPS LOCATION
# ===========================================

@app.route("/get_location", methods=["POST"])
def get_location():

    data = request.get_json()

    latitude = data.get("latitude")
    longitude = data.get("longitude")

    print("Latitude:", latitude)
    print("Longitude:", longitude)

    return jsonify({
        "status": "success",
        "latitude": latitude,
        "longitude": longitude
    })

# ===========================================
# YIELD PAGE
# ===========================================

@app.route("/yield")
def yield_page():
    return render_template("yield.html")

# ===========================================
# YIELD PREDICTION
# ===========================================

@app.route("/predict_yield", methods=["POST"])
def predict_yield():

    try:

        crop = request.form.get("crop")
        soil = request.form.get("soil")

        ph = float(request.form.get("ph"))
        rainfall = float(request.form.get("rainfall"))
        fertilizer = float(request.form.get("fertilizer"))
        area = float(request.form.get("area"))

        # If ML model available
        if yield_model:

            features = np.array([[rainfall, fertilizer, area, ph]])

            prediction = yield_model.predict(features)[0]

        else:

            prediction = round(
                ((rainfall * 0.4) +
                 (fertilizer * 0.3) +
                 (area * 12) +
                 (ph * 8)) / 10,
                2
            )

        temperature = 31
        humidity = 67

        return render_template(
            "yield.html",
            prediction=str(round(float(prediction), 2)) + " Tons",
            temperature=temperature,
            humidity=humidity,
            crop=crop,
            soil=soil
        )

    except Exception as e:

        return render_template(
            "yield.html",
            prediction="Prediction Error",
            error=str(e)
        )

# ===========================================
# WEATHER PAGE
# ===========================================

@app.route("/weather")
def weather():
    return render_template("weather.html")

# ===========================================
# WEATHER API
# ===========================================

@app.route("/get_weather", methods=["POST"])
def get_weather():

    city = request.form.get("city")

    try:

        url = f"https://api.openweathermap.org/data/2.5/weather?q={city}&appid={API_KEY}&units=metric"

        response = requests.get(url)

        data = response.json()

        if data["cod"] == 200:

            return render_template(

                "weather.html",

                city=city,
                temperature=data["main"]["temp"],
                humidity=data["main"]["humidity"],
                weather=data["weather"][0]["description"].title(),
                wind=data["wind"]["speed"]

            )

        return render_template(
            "weather.html",
            error="City not found."
        )

    except Exception as e:

        return render_template(
            "weather.html",
            error=str(e)
        )
# ===========================================
# DISEASE PAGE
# ===========================================

@app.route("/disease")
def disease():
    return render_template("disease.html")


# ===========================================
# DISEASE DETECTION
# ===========================================

@app.route("/predict_disease", methods=["POST"])
def predict_disease():

    try:

        if "file" not in request.files:
            return render_template(
                "disease.html",
                prediction="❌ Please upload a plant leaf image."
            )

        file = request.files["file"]

        if file.filename == "":
            return render_template(
                "disease.html",
                prediction="❌ Please select an image."
            )

        filepath = os.path.join(UPLOAD_FOLDER, file.filename)
        file.save(filepath)

        if disease_model is None:
            return render_template(
                "disease.html",
                prediction="⚠ Disease detection model is not available on this server.",
                image_path=filepath
            )

        img = image.load_img(filepath, target_size=(128, 128))
        img = image.img_to_array(img)
        img = img / 255.0
        img = np.expand_dims(img, axis=0)

        prediction = disease_model.predict(img)
        predicted_class = np.argmax(prediction)

        class_names = [
            "Pepper Bell Bacterial Spot",
            "Pepper Bell Healthy",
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
            "Tomato Yellow Leaf Curl Virus",
            "Tomato Mosaic Virus",
            "Tomato Healthy",
            "Unknown Plant Disease"
        ]

        result = class_names[predicted_class]

        if "Healthy" in result:

            solution = """
🌱 Plant Health Status: HEALTHY

Recommendations:
✔ Continue regular watering
✔ Apply balanced fertilizer
✔ Monitor leaves weekly
✔ Keep weeds under control
✔ Maintain soil moisture
"""

        elif "Blight" in result:

            solution = """
🦠 Disease: Blight

Treatment:
• Remove infected leaves
• Spray Copper Fungicide
• Avoid overhead watering
• Improve air circulation
• Rotate crops
"""

        elif "Bacterial" in result:

            solution = """
🧪 Disease: Bacterial Infection

Treatment:
• Spray Copper Oxychloride
• Remove infected plants
• Use certified seeds
• Avoid excessive moisture
"""

        elif "Virus" in result:

            solution = """
⚠ Viral Disease Detected

Treatment:
• Remove infected plants
• Control whiteflies/aphids
• Use resistant varieties
• Sanitize farming tools
"""

        elif "Spider" in result:

            solution = """
🐛 Spider Mite Attack

Treatment:
• Spray Neem Oil
• Increase humidity
• Apply Miticide if required
"""

        elif "Leaf Mold" in result:

            solution = """
🍃 Leaf Mold

Treatment:
• Improve ventilation
• Reduce humidity
• Apply recommended fungicide
"""

        else:

            solution = """
🌿 Unable to identify the disease with high confidence.

Suggestions:
• Upload a clearer image
• Capture only one leaf
• Use natural daylight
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


# ===========================================
# MARKET ANALYSIS
# ===========================================

@app.route("/market", methods=["GET", "POST"])
def market():

    if request.method == "POST":

        crop = request.form.get("crop")
        location = request.form.get("location")

        prices = {
            "rice": "₹2450 / Quintal",
            "wheat": "₹2325 / Quintal",
            "cotton": "₹7200 / Quintal",
            "maize": "₹2180 / Quintal",
            "tomato": "₹1800 / Quintal",
            "potato": "₹1650 / Quintal",
            "onion": "₹2500 / Quintal"
        }

        price = prices.get(crop.lower(), "₹2000 / Quintal")

        return render_template(
            "market.html",
            result=True,
            crop=crop,
            market=location,
            price=price,
            demand="📈 High Demand",
            recommendation="Good time to sell in local markets."
        )

    return render_template("market.html")


# ===========================================
# CHATBOT PAGE
# ===========================================

@app.route("/chatbot")
def chatbot():
    return render_template("chatbot.html")


# ===========================================
# SMART AGRICULTURE CHATBOT
# ===========================================

@app.route("/ask", methods=["POST"])
def ask():

    question = request.form["question"].lower().strip()

    responses = {

        "summer": """☀ Best Summer Crops

• Watermelon
• Muskmelon
• Sunflower
• Cucumber
• Corn

Use drip irrigation for better yield.""",

        "winter": """❄ Best Winter Crops

• Wheat
• Mustard
• Carrot
• Peas
• Barley""",

        "rainy": """🌧 Best Rainy Season Crops

• Rice
• Cotton
• Soybean
• Sugarcane
• Maize""",

        "fertilizer": """🌱 Fertilizer Tips

Nitrogen → Leaf Growth

Phosphorus → Root Development

Potassium → Flower & Fruit Development""",

        "soil": """🌍 Soil Health Tips

✔ Add compost

✔ Check soil pH

✔ Rotate crops

✔ Avoid overuse of chemicals""",

        "irrigation": """💧 Irrigation Tips

✔ Early Morning Watering

✔ Drip Irrigation

✔ Rainwater Harvesting""",

        "disease": """🦠 Disease Prevention

✔ Neem Oil Spray

✔ Crop Rotation

✔ Remove Infected Leaves

✔ Maintain Clean Farm""",

        "market": """📈 Market Tips

✔ Check mandi prices

✔ Store produce properly

✔ Sell during peak demand"""
    }

    answer = None

    for key in responses:
        if key in question:
            answer = responses[key]
            break

    if answer is None:

        answer = f"""
🤖 LeafLens Smart Farming Assistant

Question:
{question}

I couldn't find an exact answer.

General Advice:

🌱 Maintain healthy soil

🌦 Monitor weather regularly

💧 Irrigate properly

🦠 Protect crops from pests

📈 Monitor market prices before selling
"""

    return render_template(
        "chatbot.html",
        question=question,
        answer=answer
    )
# ===========================================
# ERROR HANDLERS
# ===========================================

@app.errorhandler(404)
def page_not_found(error):
    return render_template(
        "404.html",
        message="The page you are looking for does not exist."
    ), 404


@app.errorhandler(500)
def internal_server_error(error):
    return render_template(
        "500.html",
        message="Something went wrong on the server."
    ), 500


# ===========================================
# HEALTH CHECK
# ===========================================

@app.route("/health")
def health():
    return {
        "status": "running",
        "application": "LeafLens AI",
        "version": "2.0"
    }


# ===========================================
# START APPLICATION
# ===========================================

if __name__ == "__main__":

    PORT = int(os.environ.get("PORT", 5000))

    print("=" * 60)
    print("🌿 LeafLens AI Smart Agriculture System")
    print("=" * 60)

    if yield_model is not None:
        print("✅ Yield Prediction Model Loaded")
    else:
        print("⚠ Yield Prediction Model Not Found")

    if disease_model is not None:
        print("✅ Disease Detection Model Loaded")
    else:
        print("⚠ Disease Detection Model Not Found")

    print(f"🚀 Server Starting on Port {PORT}")
    print("=" * 60)

    app.run(
        host="0.0.0.0",
        port=PORT,
        debug=False
    )