from flask import Flask, render_template, request,jsonify, redirect, url_for, flash, session, send_from_directory
from flask import request as flask_request 
from flask_sqlalchemy import SQLAlchemy
from werkzeug.security import generate_password_hash, check_password_hash
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
import os, json, re
import uuid
import google.generativeai as genai
from dotenv import load_dotenv
from joblib import load
from datetime import datetime




load_dotenv()

# Config: choose database from env or fallback to sqlite for quick testing
DATABASE_URL = os.environ.get("DATABASE_URL")  # e.g. mysql+pymysql://user:pwd@localhost/db
if not DATABASE_URL:
    # fallback sqlite in project folder (no extra setup required)
    os.makedirs("data", exist_ok=True)
    DATABASE_URL = "sqlite:///data/dev.db"

SECRET_KEY = os.environ.get("FLASK_SECRET", "dev-secret-change-me")


# Configure Gemini API
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

# from flask import session # Session import not used in provided code, kept commented for brevity

# Initialize Flask App
# Note: Template folder is 'Templates', Static folder is 'Static'
app = Flask(__name__, template_folder='Templates', static_folder='Static') 
app.config['SQLALCHEMY_DATABASE_URI'] = DATABASE_URL
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
app.secret_key = SECRET_KEY
# Initialize DB
db = SQLAlchemy(app)

# User model
class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(120), unique=True, nullable=False, index=True)
    name = db.Column(db.String(200), nullable=True)
    password_hash = db.Column(db.String(300), nullable=False)

    def set_password(self, password):
        self.password_hash = generate_password_hash(password)

    def check_password(self, password):
        return check_password_hash(self.password_hash, password)
    
class Order(db.Model):
    __tablename__ = "orders"

    id = db.Column(db.Integer, primary_key=True)
    order_id = db.Column(db.String(20))
    name = db.Column(db.String(100))
    phone = db.Column(db.String(20))
    address = db.Column(db.Text)
    pincode = db.Column(db.String(10))
    city = db.Column(db.String(50))
    state = db.Column(db.String(50))
    total_amount = db.Column(db.Integer)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)


class OrderItem(db.Model):
    __tablename__ = "order_items"   # important fix

    id = db.Column(db.Integer, primary_key=True)
    order_id = db.Column(db.String(20))
    product_title = db.Column(db.String(200))
    price = db.Column(db.Integer)
    qty = db.Column(db.Integer)
    line_total = db.Column(db.Integer)
    img = db.Column(db.Text)



# Helper to get current user (returns User or None)
def current_user():
    uname = session.get("user")
    if not uname:
        return None
    return User.query.filter_by(username=uname).first()

# Create DB tables if not exists (on startup)
with app.app_context():
    db.create_all()

# Configure Gemini API
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

# Load Gemini key (optional)
api_key = os.getenv("GOOGLE_API_KEY")

if api_key:
    try:
        genai.configure(api_key=api_key)
        model = genai.GenerativeModel("gemini-1.5-flash")
        print("✅ Gemini AI connected successfully!")
    except Exception as e:
        print("⚠️ Gemini setup failed:", e)
        model = None
else:
    print("⚠️ No Gemini API key found, running in Offline Mode.")
    model = None

# --- Paths ---
MODEL_ACCURACY = 0.909
MODEL_PATH = os.path.join('model', 'kisaanly_model.h5')
UPLOAD_DIR = os.path.join('static', 'uploads')
os.makedirs(UPLOAD_DIR, exist_ok=True)

# --- Load Crop Disease Model ---
try:
    print("📌 Loading trained Kisaanly model...")

    model = load_model("model/kisaanly_model.h5")

    # Load class indices
    with open("model/class_indices.json") as f:
        class_indices = json.load(f)

    # Reverse map: index → class label
    index_to_class = {v: k for k, v in class_indices.items()}

    print("✅ Kisaanly model loaded successfully!")

except Exception as e:
    print(f"❌ Error loading model: {e}")
    model = None

# --- Load Market Price Model ---
try:
    label_encoder = load("label_encoder.pkl")
    market_model = load("market_price_model.pkl")
    print("✅ Market model and label encoder loaded successfully!")
except Exception as e:
    print("❌ Error loading market model:", e)


# --- Constants ---
IMG_SIZE = (224, 224)

# --- Disease info (short) ---
# Note: Keeping the disease information dictionary from your original code
disease_info = {
    'Pepper__bell___Bacterial_spot': {
        'desc': 'Bacterial spot causes small, dark, water-soaked lesions on pepper leaves and fruits.',
        'remedy': 'Use copper-based bactericides and avoid overhead irrigation.'
    },

    'Pepper__bell___healthy': {
        'desc': 'No disease detected — the bell pepper leaf appears healthy.',
        'remedy': 'Maintain good watering and pest monitoring.'
    },

    'Potato___Early_blight': {
        'desc': 'Early blight causes brown spots with concentric rings on potato leaves.',
        'remedy': 'Use fungicides like chlorothalonil and practice crop rotation.'
    },

    'Potato___Late_blight': {
        'desc': 'Late blight spreads fast, showing dark, water-soaked lesions on leaves.',
        'remedy': 'Remove infected plants and apply copper fungicide weekly.'
    },

    'Potato___healthy': {
        'desc': 'The potato plant appears healthy with no visible disease.',
        'remedy': 'Maintain regular fertilization and proper irrigation.'
    },

    'Tomato_Bacterial_spot': {
        'desc': 'Small brown spots appear on leaves and fruits caused by bacteria.',
        'remedy': 'Apply copper sprays and avoid water splashing on leaves.'
    },

    'Tomato_Early_blight': {
        'desc': 'Circular brown spots with rings appear on older tomato leaves.',
        'remedy': 'Use mancozeb or chlorothalonil fungicides.'
    },

    'Tomato_Late_blight': {
        'desc': 'Dark, greasy-looking lesions form rapidly on tomato leaves.',
        'remedy': 'Destroy infected plants and apply copper fungicide.'
    },

    'Tomato_Leaf_Mold': {
        'desc': 'Yellow spots on upper leaf surface with fuzzy mold underneath.',
        'remedy': 'Reduce humidity, improve ventilation, and use resistant varieties.'
    },

    'Tomato_Septoria_leaf_spot': {
        'desc': 'Many small circular spots with dark borders on leaves.',
        'remedy': 'Apply fungicides and remove affected leaves.'
    },

    'Tomato_Spider_mites_Two_spotted_spider_mite': {
        'desc': 'Leaves show light dots and fine webbing due to spider mites.',
        'remedy': 'Spray neem oil or insecticidal soap.'
    },

    'Tomato__Target_Spot': {
        'desc': 'Target-shaped brown lesions appear on tomato leaves.',
        'remedy': 'Use triazole fungicides and avoid dense planting.'
    },

    'Tomato__Tomato_YellowLeaf__Curl_Virus': {
        'desc': 'Leaves curl upward and become yellow due to TYLCV virus.',
        'remedy': 'Control whiteflies and grow virus-resistant varieties.'
    },

    'Tomato__Tomato_mosaic_virus': {
        'desc': 'Causes mosaic pattern and distortion on tomato leaves.',
        'remedy': 'Remove infected plants and disinfect tools.'
    },

    'Tomato_healthy': {
        'desc': 'The tomato leaf is healthy with no disease.',
        'remedy': 'Maintain regular watering and check for pests.'
    }
}


# --- ROUTES ---

@app.route('/')
def home():
    """Main homepage (Dashboard of modules)"""
    return render_template('home.html')


@app.route('/CropDiseasePrediction')
def crop_disease_prediction():
    """Crop Disease Detection Page"""
    return render_template('CropDiseasePrediction/index.html')


@app.route('/predict', methods=['POST'])
def predict():
    """Handle AJAX prediction request"""
    if model is None:
        return jsonify({'error': 'Model not loaded. Cannot perform prediction.'})
        
    try:
        file = request.files['file']
        if not file:
            return jsonify({'error': 'No file uploaded.'})

        ext = os.path.splitext(file.filename)[1]
        filename = f"{uuid.uuid4().hex}{ext}"
        filepath = os.path.join(UPLOAD_DIR, filename)
        file.save(filepath)

        # Preprocess image
        img = image.load_img(filepath, target_size=IMG_SIZE)
        img_array = image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0) / 255.0

        preds = model.predict(img_array)
        idx = np.argmax(preds)
        predicted_class = index_to_class[idx]

        confidence = float(np.max(preds))

        info = disease_info.get(predicted_class, {'desc': 'No info', 'remedy': 'N/A'})

        return jsonify({
    'prediction': predicted_class,
    'confidence': round(confidence * 100, 2),
    'model_accuracy': round(MODEL_ACCURACY * 100, 2),
    'description': info['desc'],
    'remedy': info['remedy'],
    'img_path': f"/Static/uploads/{filename}"
})


    except Exception as e:
        print(f"Prediction Error: {e}")
        return jsonify({'error': f'An error occurred during prediction: {str(e)}'})


# --- Other Pages ---
@app.route('/WeatherAdvisory')
def weather_page():
    return render_template('WeatherAdvisory/index.html')

@app.route('/FinancialPlanning')
def finance_page():
    return render_template('FinancialPlanning/index.html')

@app.route('/GovSubsidy')
def subsidy_page():
    return render_template('GovSubsidy/index.html')

@app.route("/market")
def market():
    if "user_id" not in session:   # user not logged in
        return redirect(url_for("login"))
    return redirect(url_for("ECommerce"))   # user already logged in


# Register
@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form.get('username', '').strip().lower()
        password = request.form.get('password', '')
        name = request.form.get('name', '').strip()

        if not username or not password:
            flash("Please enter username and password", "error")
            return redirect(url_for('register'))

        if User.query.filter_by(username=username).first():
            flash("Username already exists", "error")
            return redirect(url_for('register'))

        u = User(username=username, name=name)
        u.set_password(password)
        db.session.add(u)
        db.session.commit()
        flash("Registration successful. Please log in.", "success")
        return redirect(url_for('login'))

    return render_template('auth/register.html')

# Login
@app.route('/login', methods=['GET', 'POST'])
def login():
    next_url = request.args.get('next') or url_for('ecommerce_page')
    if request.method == 'POST':
        username = request.form.get('username', '').strip().lower()
        password = request.form.get('password', '')

        user = User.query.filter_by(username=username).first()
        if user and user.check_password(password):
            session['user'] = user.username
            flash(f"Welcome {user.name or user.username}", "success")
            return redirect(request.form.get('next') or next_url)
        flash("Invalid credentials", "error")
        return redirect(url_for('login', next=next_url))

    return render_template('auth/login.html', next=next_url)

# Logout
@app.route('/logout')
def logout():
    session.pop('user', None)
    flash("Logged out", "info")
    return redirect(url_for('home'))

# Protected E-Commerce page
@app.route('/ECommerce')
def ecommerce_page():
    if not current_user():
        # redirect to login and pass next so user returns after login
        return redirect(url_for('login', next=url_for('ecommerce_page')))
    user = current_user()
    return render_template('ECommerce/index.html', user=user)

@app.route('/ecom')
def ecom_home():
    return render_template('ECommerce/index.html')


@app.route('/ecom/cattle')
def ecom_cattle():
    return render_template('ECommerce/assets/cattle.html')


@app.route('/ecom/equipments')
def ecom_equipments():
    return render_template('ECommerce/assets/equipments.html')


@app.route('/ecom/fertilizer')
def ecom_fertilizer():
    return render_template('ECommerce/assets/fertilizer.html')


@app.route('/ecom/organic-nutrition')
def ecom_organic_nutrition():
    return render_template('ECommerce/assets/organic-nutrition.html')


@app.route('/ecom/organic-protection')
def ecom_organic_protection():
    return render_template('ECommerce/assets/organic-protection.html')


@app.route('/ecom/pesticides')
def ecom_pesticides():
    return render_template('ECommerce/assets/pesticides.html')


@app.route('/ecom/products')
def ecom_products():
    return render_template('ECommerce/assets/products.html')


@app.route('/ecom/seeds')
def ecom_seeds():
    return render_template('ECommerce/assets/seeds.html')


@app.route('/ecom/tools')
def ecom_tools():
    return render_template('ECommerce/assets/tools.html')

# -----------------------------------
# CART + PAYMENT SYSTEM  (Merged safely)
# -----------------------------------

# --- CART HELPERS ---
def get_cart():
    return session.get("cart", {})

def save_cart(cart):
    session["cart"] = cart
    session.modified = True

# --- ADD TO CART ---
@app.route('/cart/add/<int:product_id>', methods=['POST'])
def add_to_cart(product_id):
    cart = get_cart()
    pid = str(product_id)

    if pid not in cart:
        cart[pid] = {"qty": 1}
    else:
        cart[pid]["qty"] += 1

    save_cart(cart)
    return jsonify({"status": "success", "cart": cart})

# --- GET CART DATA ---
@app.route("/cart/data")
def cart_data():
    cart = get_cart()
    result = []

    for pid_str, info in cart.items():
        pid = int(pid_str)
        prod = ALL_PRODUCTS.get(pid)

        if prod:
            result.append({
                "id": pid,
                "title": prod["title"],
                "price": prod["price"],
                "img": prod["img"],
                "vendor": prod["vendor"],
                "meta": prod["meta"],
                "qty": info["qty"]
            })

    return jsonify(result)

# --- UPDATE QTY ---
@app.route("/cart/update/<int:pid>", methods=["POST"])
def cart_update(pid):
    cart = get_cart()
    data = request.get_json()
    action = data.get("action")
    key = str(pid)

    if key in cart:
        if action == "inc":
            cart[key]["qty"] += 1
        elif action == "dec":
            cart[key]["qty"] -= 1
            if cart[key]["qty"] <= 0:
                cart.pop(key, None)

    save_cart(cart)
    return jsonify({"status": "ok"})

# --- REMOVE ITEM ---
@app.route("/cart/remove/<int:pid>", methods=["POST"])
def cart_remove(pid):
    cart = get_cart()
    key = str(pid)

    if key in cart:
        cart.pop(key)

    save_cart(cart)
    return jsonify({"status": "removed"})

# --- CART PAGE ---
@app.route("/cart")
def view_cart_page():
    return render_template("cart.html")


# ----------------------------------------
# PAYMENT SYSTEM (Fake Gateway)
# ----------------------------------------

## --- CHECKOUT PAGE ---
@app.route("/checkout")
def checkout():
    cart = get_cart()

    # If no items, redirect back
    if not cart:
        flash("Your cart is empty!")
        return redirect("/cart")

    # Calculate total
    total = 0
    items = []
    for pid_str, info in cart.items():
        pid = int(pid_str)
        prod = ALL_PRODUCTS.get(pid)
        if prod:
            qty = info.get("qty", 1)
            total += prod["price"] * qty
            items.append({
                "title": prod["title"],
                "qty": qty,
                "price": prod["price"],
                "img": prod["img"]
            })

    # Render checkout page
    return render_template(
        "checkout.html",
        total=total,
        items=items
    )

  

@app.route("/save_address", methods=["POST"])
def save_address():
    delivery = {
        "name": request.form.get("name"),
        "phone": request.form.get("phone"),
        "address": request.form.get("address"),
        "pincode": request.form.get("pincode"),
        "city": request.form.get("city"),
        "state": request.form.get("state")
    }

    # Save in session
    session["delivery"] = delivery

    # Calculate amount from cart
    cart = get_cart()
    total = sum(ALL_PRODUCTS[int(pid)]["price"] * info["qty"] for pid, info in cart.items())

    # Save total
    session["checkout_amount"] = total

    return redirect("/payment")



# --- PAYMENT PAGE (Fake Gateway UI) ---
@app.route("/payment")
def payment():
    amount = session.get("checkout_amount", 0)

    if amount == 0:
        return redirect("/checkout")

    # Create order ID so it is available for the payment page
    order_id = "ORD" + uuid.uuid4().hex[:10].upper()
    session["order_id"] = order_id

    return render_template("payment.html", amount=amount, order_id=order_id)



# --- OTP PAGE ---
@app.route("/otp", methods=["GET", "POST"])
def otp():
    if request.method == "POST":
        return redirect("/payment_success")
    return render_template("otp.html")


# --- PAYMENT SUCCESS PAGE ---
@app.route("/payment_success")
def payment_success():
    amount = session.get("checkout_amount", 0)
    order_id = session.get("order_id")
    delivery = session.get("delivery", {})

    if amount == 0:
        return redirect("/checkout")

    cart = get_cart()
    items = []

    # Calculate items
    for pid_str, info in cart.items():
        pid = int(pid_str)
        prod = ALL_PRODUCTS.get(pid)

        if prod:
            line_total = prod["price"] * info["qty"]
            items.append({
                "title": prod["title"],
                "qty": info["qty"],
                "price": prod["price"],
                "line_total": line_total,
                "img": prod["img"]
            })

    # ------------------------
    # SAVE ORDER IN DATABASE
    # ------------------------
    new_order = Order(
        order_id=order_id,
        name=delivery.get("name"),
        phone=delivery.get("phone"),
        address=delivery.get("address"),
        pincode=delivery.get("pincode"),
        city=delivery.get("city"),
        state=delivery.get("state"),
        total_amount=amount
    )

    db.session.add(new_order)
    db.session.commit()

    # Save order items
    for item in items:
        oi = OrderItem(
            order_id=order_id,
            product_title=item["title"],
            price=item["price"],
            qty=item["qty"],
            line_total=item["line_total"],
            img=item["img"]
        )
        db.session.add(oi)

    db.session.commit()

    # Clear cart
    session["cart"] = {}
    session.modified = True

    return render_template(
        "payment_success.html",
        amount=amount,
        order_id=order_id,
        items=items,
        address=delivery
    )











# Central product registry (All products used across pages).
# Key = integer product id -> value = dict with title, price, img, vendor, meta
ALL_PRODUCTS = {
    # CATTLE (101-124)
    101: {"id":101, "title":"Amul Dairy Feed — 50 kg", "meta":"50 kg", "price":1800, "vendor":"Amul Agro", "img":"https://picsum.photos/seed/cowfeed1/400/300"},
    102: {"id":102, "title":"Green Fodder Seeds — 1 kg", "meta":"1 kg", "price":320, "vendor":"Vijaya Agri", "img":"https://picsum.photos/seed/fodder/400/300"},
    103: {"id":103, "title":"Mineral Mixture Plus — 5 kg", "meta":"5 kg", "price":950, "vendor":"IndoFarm", "img":"https://picsum.photos/seed/mineral/400/300"},
    104: {"id":104, "title":"Dairy Growth Pellets — 25 kg", "meta":"25 kg", "price":1200, "vendor":"CowBoost", "img":"https://picsum.photos/seed/pellets/400/300"},
    105: {"id":105, "title":"Balanced Fodder Mix — 10 kg", "meta":"10 kg", "price":650, "vendor":"FeedPro", "img":"https://picsum.photos/seed/fodder2/400/300"},
    106: {"id":106, "title":"Protein Rich Mineral — 2 kg", "meta":"2 kg", "price":480, "vendor":"NutriCow", "img":"https://picsum.photos/seed/mineral2/400/300"},
    107: {"id":107, "title":"Silage Additive — 1 L", "meta":"1 L", "price":300, "vendor":"SilageX", "img":"https://picsum.photos/seed/silage/400/300"},
    108: {"id":108, "title":"Green Maize Fodder Seeds — 2 kg", "meta":"2 kg", "price":550, "vendor":"GreenGrow", "img":"https://picsum.photos/seed/maizefod/400/300"},
    109: {"id":109, "title":"Calf Starter Mash — 20 kg", "meta":"20 kg", "price":1400, "vendor":"StartRight", "img":"https://picsum.photos/seed/calf/400/300"},
    110: {"id":110, "title":"Mineral Salt Block", "meta":"2 kg", "price":250, "vendor":"SaltWell", "img":"https://picsum.photos/seed/saltblock/400/300"},
    111: {"id":111, "title":"Hay Conditioner — 1 L", "meta":"1 L", "price":360, "vendor":"HayCare", "img":"https://picsum.photos/seed/hay/400/300"},
    112: {"id":112, "title":"High Energy Feed — 30 kg", "meta":"30 kg", "price":2200, "vendor":"EnergyFeed", "img":"https://picsum.photos/seed/energy/400/300"},
    113: {"id":113, "title":"Leafy Fodder Seeds — 1 kg", "meta":"1 kg", "price":280, "vendor":"VegiFarm", "img":"https://picsum.photos/seed/leafy/400/300"},
    114: {"id":114, "title":"Trace Mineral Mix — 1 kg", "meta":"1 kg", "price":520, "vendor":"MicroMix", "img":"https://picsum.photos/seed/trace/400/300"},
    115: {"id":115, "title":"Organic Cattle Feed — 20 kg", "meta":"20 kg", "price":1950, "vendor":"Organica", "img":"https://picsum.photos/seed/organiccattle/400/300"},
    116: {"id":116, "title":"Silage Seed Mix — 5 kg", "meta":"5 kg", "price":780, "vendor":"SilageSeed", "img":"https://picsum.photos/seed/silage2/400/300"},
    117: {"id":117, "title":"Calf Milk Replacer — 1 L", "meta":"1 L", "price":420, "vendor":"CalfCare", "img":"https://picsum.photos/seed/milk/400/300"},
    118: {"id":118, "title":"Balanced Feed Pellets — 15 kg", "meta":"15 kg", "price":1250, "vendor":"FeedMaster", "img":"https://picsum.photos/seed/pellet2/400/300"},
    119: {"id":119, "title":"Fodder Booster — 1 L", "meta":"1 L", "price":340, "vendor":"BoostAgri", "img":"https://picsum.photos/seed/booster/400/300"},
    120: {"id":120, "title":"Mineral Fortifier — 3 kg", "meta":"3 kg", "price":690, "vendor":"FortiMix", "img":"https://picsum.photos/seed/forti/400/300"},
    121: {"id":121, "title":"Haylage Wrap — roll", "meta":"roll", "price":1500, "vendor":"WrapIt", "img":"https://picsum.photos/seed/wrap/400/300"},
    122: {"id":122, "title":"Protein Concentrate — 10 kg", "meta":"10 kg", "price":980, "vendor":"ProCon", "img":"https://picsum.photos/seed/protein/400/300"},
    123: {"id":123, "title":"Fodder Seed Premium — 3 kg", "meta":"3 kg", "price":620, "vendor":"SeedQuality", "img":"https://picsum.photos/seed/premiumfod/400/300"},
    124: {"id":124, "title":"Mineral Balance Pack — 7 kg", "meta":"7 kg", "price":1750, "vendor":"BalanceCo", "img":"https://picsum.photos/seed/balance/400/300"},

    # SEEDS (1–12) — updated with REAL images from seeds.html
1: {
    "id": 1,
    "title": "Tomato Seeds — Hybrid",
    "meta": "500 g",
    "price": 120,
    "vendor": "GreenFarm",
    "img": "https://encrypted-tbn0.gstatic.com/shopping?q=tbn:ANd9GcRliEStsyXzHHVs8lChW6Xr2U5SOUMykA8j5II917BQmmV8kAQ1Rnetn0fE-MVz3RwsqLyTwqD-d38_L857uMtLXqL2Hpl_s9WC1TBcmCw&usqp=CAc"
},
2: {
    "id": 2,
    "title": "Corn Seeds — Sweet",
    "meta": "1 kg",
    "price": 220,
    "vendor": "AgroCo",
    "img": "https://encrypted-tbn1.gstatic.com/shopping?q=tbn:ANd9GcQLPKb2rro__toaWgh-CVs6zczbFPu5Ug9fG3W_LNkz35-LwQMtLXb2S-M0G4CO9s4B_gJZXbrzJm5v3Y6KKR7rZSugn3obe0h9Zm6oN584"
},
3: {
    "id": 3,
    "title": "Okra (Ladyfinger) Seeds",
    "meta": "250 g",
    "price": 90,
    "vendor": "SeedMart",
    "img": "https://encrypted-tbn1.gstatic.com/shopping?q=tbn:ANd9GcSfduT1XPvoDAhYVdht4O3I8lRYqaUZzJqYr5NRAMXGO9nlUsf--eg-n0x0jQ_2rstDOW_qvtnGnKyfSMMfNKJE-XssEokZt3BG4Nt2Up8uvoj5BcQiqEDEYg&usqp=CAc"
},
4: {
    "id": 4,
    "title": "Sunflower Seeds — Oil",
    "meta": "1 kg",
    "price": 300,
    "vendor": "SunGrow",
    "img": "https://encrypted-tbn0.gstatic.com/shopping?q=tbn:ANd9GcQYFDHLkvyNCsBVi-22unhFDBIja94YtAyKdlXzeNyWVMtZRCydHGNI22KOeq722APJTWDZod4fXXlr5DnJPqK00asn06fMU1XoT5SdWX8-"
},
5: {
    "id": 5,
    "title": "Chili Seeds — Hot",
    "meta": "50 g",
    "price": 60,
    "vendor": "SpiceSeed",
    "img": "https://encrypted-tbn0.gstatic.com/shopping?q=tbn:ANd9GcQvcj3T0wNwOAEbRV4GRC2_7iyoJbgxYRNLiJWlXCkkdQ-PHYkYU3Qr9hILfp5VmUsb3AJGjpRs9O6827mn7sCv-CP2eQtkc7RF7RlTT27V&usqp=CAc"
},
6: {
    "id": 6,
    "title": "Wheat Seeds — Best Yield",
    "meta": "5 kg",
    "price": 850,
    "vendor": "GrainPro",
    "img": "https://encrypted-tbn3.gstatic.com/shopping?q=tbn:ANd9GcS_fHUlVg4Adb5Pg1_TZxmVm_gbT8-lVOm2cIeiJ1urZ2JizOT9tyW_m82xPikCDyp0WKpW6ausa0vEfjMPMjhyyQ3_Srri-w"
},
7: {
    "id": 7,
    "title": "Rice Seeds — Sona Masuri",
    "meta": "2 kg",
    "price": 420,
    "vendor": "PaddyPlus",
    "img": "https://encrypted-tbn0.gstatic.com/shopping?q=tbn:ANd9GcRb7IFFLF986ewurRD9KZ_TAaByWAeZsQwfaFJVhn9yruH_DeKnVQvqPZOt4UdyMgELoGHnC9PGWF7aRYs-As-eYst7S7khvF7ktKv7GM4"
},
8: {
    "id": 8,
    "title": "Cucumber Seeds — Crisp",
    "meta": "100 g",
    "price": 140,
    "vendor": "VegiGrow",
    "img": "https://encrypted-tbn0.gstatic.com/shopping?q=tbn:ANd9GcQL_6u3uG0as4cRsFsITS-VQ7Og1Loo2jO07Uu4yIpxYTTDVqR9nPYgirJMEki92pjp4UuaxgU_3yOxgDRRBKin4gJ5nzUzYpkUt3RPY3g89Q10-s-sBzNMwg&usqp=CAc"
},
9: {
    "id": 9,
    "title": "Brinjal (Eggplant) Seeds",
    "meta": "100 g",
    "price": 110,
    "vendor": "SeedMart",
    "img": "https://encrypted-tbn1.gstatic.com/shopping?q=tbn:ANd9GcRYf50iDqcxAFXaH43yRBRolG0JYptFh1LjwYM0MdRPHRlJUzjZK5d5Y61KkwPMEaxhpKnogSbJXszqYpF7AYC5N8UR59yLuod6N9ys3G4&usqp=CAc"
},
10: {
    "id": 10,
    "title": "Spinach Seeds — Quick Grow",
    "meta": "50 g",
    "price": 45,
    "vendor": "Leafy",
    "img": "https://encrypted-tbn2.gstatic.com/shopping?q=tbn:ANd9GcTua8_OidGcCfSyhGd3eS3qQPwwdZ8umcGCHjsQCgX1m7Wb0gXx9fyhI3PY6e9Rv_l3F24Xs5Vvea_QfcJyP8TRGLt9SUa7q1G6o1_IYbcS&usqp=CAc"
},
11: {
    "id": 11,
    "title": "Apple Seeds — Mini",
    "meta": "5 g",
    "price": 1800,
    "vendor": "FruitCo",
    "img": "https://encrypted-tbn0.gstatic.com/shopping?q=tbn:ANd9GcSCby8w6vmBrvLTfy3LAqdoBS4qchR2BX4mKGeEOkOUymg_NLQlaWZX-qQEqeOH2yunXASOL3iOvJBssQcm5WzxX37F5G3D"
},
12: {
    "id": 12,
    "title": "Orange Seeds — Citrus",
    "meta": "10 g",
    "price": 1500,
    "vendor": "CitrusFarm",
    "img": "https://encrypted-tbn0.gstatic.com/shopping?q=tbn:ANd9GcRbG6UQNeQ762eAI1bTDT4oo9x_cIFfujmspVnE3XLfvxGtSoLxbl-YHPwVPbOQnb6tj4nf2qYh4qHnme7xym7_bb_NRloRe-EKAMXxnF4I7xwyyg7w_yst"
},

    # PESTICIDES (601-609)
    601: {"id":601, "title":"Acephate 75% SP — 1 kg", "meta":"Powerful insecticide", "price":350, "vendor":"Adama", "img":"https://picsum.photos/seed/acephate/400/300"},
    602: {"id":602, "title":"Imidacloprid 17.8% SL — 500 ml", "meta":"Sucking pest control", "price":480, "vendor":"Bayer", "img":"https://picsum.photos/seed/imidacloprid/400/300"},
    603: {"id":603, "title":"Chlorpyriphos 20% EC — 1 L", "meta":"Termite & soil pest", "price":320, "vendor":"PI Industries", "img":"https://picsum.photos/seed/chloro/400/300"},
    604: {"id":604, "title":"Mancozeb 75% WP — 1 kg", "meta":"Broad-spectrum fungicide", "price":260, "vendor":"Rallis", "img":"https://picsum.photos/seed/manco/400/300"},
    605: {"id":605, "title":"Hexaconazole 5% EC — 500 ml", "meta":"Systemic fungicide", "price":380, "vendor":"Tata Agro", "img":"https://picsum.photos/seed/hexa/400/300"},
    606: {"id":606, "title":"Metalaxyl + Mancozeb — 1 kg", "meta":"Downy mildew control", "price":450, "vendor":"Syngenta", "img":"https://picsum.photos/seed/meta/400/300"},
    607: {"id":607, "title":"Glyphosate 41% SL — 1 L", "meta":"Non-selective weedicide", "price":520, "vendor":"UPL", "img":"https://picsum.photos/seed/glyph/400/300"},
    608: {"id":608, "title":"Paraquat Dichloride — 500 ml", "meta":"Fast weed control", "price":280, "vendor":"Tagros", "img":"https://picsum.photos/seed/para/400/300"},
    609: {"id":609, "title":"Pendimethalin 30% EC — 1 L", "meta":"Pre-emergent herbicide", "price":490, "vendor":"Crystal", "img":"https://picsum.photos/seed/pendi/400/300"},

    # EQUIPMENT (201-212)
    201: {"id":201, "title":"Mahindra Mini Tractor 25HP", "meta":"25 HP", "price":480000, "vendor":"Mahindra", "img":"https://picsum.photos/seed/tractor1/400/300"},
    202: {"id":202, "title":"Power Tiller 7HP", "meta":"7 HP", "price":62000, "vendor":"Greaves", "img":"https://picsum.photos/seed/tiller1/400/300"},
    203: {"id":203, "title":"16L Battery Sprayer", "meta":"16 L", "price":3800, "vendor":"FarmKing", "img":"https://picsum.photos/seed/sprayer1/400/300"},
    204: {"id":204, "title":"Brush Cutter 2.5HP", "meta":"2.5 HP", "price":12000, "vendor":"KisanKraft", "img":"https://picsum.photos/seed/cutter1/400/300"},
    205: {"id":205, "title":"Diesel Rotavator", "meta":"Multi Soil Use", "price":85000, "vendor":"AgroTech", "img":"https://picsum.photos/seed/rotavator/400/300"},
    206: {"id":206, "title":"Heavy Duty Tractor 45HP", "meta":"45 HP", "price":720000, "vendor":"Swaraj", "img":"https://picsum.photos/seed/tractor2/400/300"},
    207: {"id":207, "title":"Knapsack Sprayer", "meta":"Manual", "price":1800, "vendor":"SprayPro", "img":"https://picsum.photos/seed/sprayer2/400/300"},
    208: {"id":208, "title":"Seed Drill Machine", "meta":"Multi Crop", "price":35000, "vendor":"FieldMaster", "img":"https://picsum.photos/seed/drill/400/300"},
    209: {"id":209, "title":"Mini Power Tiller 3HP", "meta":"3 HP", "price":38000, "vendor":"GrowTech", "img":"https://picsum.photos/seed/tiller3/400/300"},
    210: {"id":210, "title":"Electric Sprayer Pro", "meta":"Cordless", "price":6200, "vendor":"SprayX", "img":"https://picsum.photos/seed/sprayer3/400/300"},
    211: {"id":211, "title":"Hydraulic Reversible Plough", "meta":"2 furrow", "price":68000, "vendor":"FarmPlough", "img":"https://picsum.photos/seed/plough/400/300"},
    212: {"id":212, "title":"Mini Tractor 18HP", "meta":"18 HP", "price":320000, "vendor":"VST", "img":"https://picsum.photos/seed/tractor3/400/300"},

    # (You can extend this dict with products from other pages as needed)
}








# Simple API to check login status
@app.route('/api/me')
def api_me():
    u = current_user()
    return jsonify({"user": u.username, "name": u.name} if u else None)

# Simple debug route to create a test user (optional)
@app.route('/create_test_user')
def create_test_user():
    if User.query.filter_by(username="test").first():
        return "Test user exists"
    u = User(username="test")
    u.set_password("test123")
    u.name = "Test User"
    db.session.add(u)
    db.session.commit()
    return "Created test user: test / test123"


@app.route('/FAQs')
def faqs_page():
    return render_template('FAQs/index.html')

@app.route('/FertilizerAndCropRecommend')
def fertilizer_crop_recommend_page():
    return render_template('FertilizerAndCropRecommend/index.html')

@app.route('/FinancialPlanner')
def Financial_planner_page():
    return render_template('FinancialPlanner/index.html')

@app.route("/MarketPricePredictor", methods=["GET", "POST"])
def MarketPricePredictor():
    # Load commodities from label encoder (or fallback)
    try:
        commodities = sorted(list(label_encoder.classes_))
    except:
        commodities = [
            "Wheat", "Rice", "Maize", "Sugarcane", "Cotton", "Soybean", "Groundnut",
            "Bajra", "Jowar", "Barley", "Pulses", "Moong", "Urad", "Masoor",
            "Chana", "Mustard", "Sunflower", "Potato", "Onion", "Tomato",
            "Brinjal", "Cauliflower", "Cabbage", "Carrot", "Peas", "Capsicum",
            "Banana", "Apple", "Grapes", "Mango", "Papaya"
        ]

    prediction = None
    state = None
    district = None

    # Traditional POST (form submit without JS)
    if request.method == "POST":
        try:
            state = request.form.get("state")
            district = request.form.get("district")
            commodity = request.form.get("commodity")

            msp = request.form.get("msp")
            p17 = request.form.get("p17")
            p16 = request.form.get("p16")

            if not commodity:
                raise ValueError("Commodity is required")

            msp = float(msp) if msp else 0
            p17 = float(p17) if p17 else 0
            p16 = float(p16) if p16 else 0

            # Encode commodity
            encoded = label_encoder.transform([commodity])[0]

            X = np.array([[encoded, msp, p17, p16]])
            prediction = round(float(market_model.predict(X)[0]), 2)

        except Exception as e:
            prediction = f"Error: {str(e)}"

    return render_template(
        "MarketPricePredictor/Index.html",
        commodities=commodities,
        prediction=prediction,
        state=state,
        district=district
    )


# ---------------------------------------------------------
# API for JavaScript prediction
# ---------------------------------------------------------
@app.route("/api/predict_price", methods=["POST"])
def api_predict_price():
    try:
        data = request.get_json()

        commodity = data.get("commodity")
        state = data.get("state")
        district = data.get("district")

        p16 = data.get("p16")
        p17 = data.get("p17")
        msp = data.get("msp")

        if not commodity:
            return jsonify({"error": "Commodity is required"}), 400

        # Encode commodity safely
        try:
            commodity_encoded = label_encoder.transform([commodity])[0]
        except:
            return jsonify({"error": "Commodity not found in label encoder"}), 400

        # Convert numbers
        p16 = float(p16) if p16 else 0
        p17 = float(p17) if p17 else 0
        msp = float(msp) if msp else 0

        # Predict
        X = np.array([[commodity_encoded, msp, p17, p16]])
        predicted = float(market_model.predict(X)[0])

        # Trend logic
        last_prices = []
        if p16 > 0:
            last_prices.append(p16)
        if p17 > 0:
            last_prices.append(p17)

        trend = ""
        if last_prices:
            if predicted > last_prices[-1]:
                trend = "Rising 📈"
            elif predicted < last_prices[-1]:
                trend = "Falling 📉"
            else:
                trend = "Stable —"

        return jsonify({
            "commodity": commodity,
            "predicted_price": round(predicted, 2),
            "last_prices": last_prices,
            "trend": trend
        })

    except Exception as e:
        return jsonify({"error": "Server error", "details": str(e)}), 500


@app.route("/chatbot", methods=["POST"])
def chatbot():
    """Chatbot route that uses Gemini when available, else fallback replies."""
    data = request.get_json()
    user_message = data.get("message", "").lower()

    # --- AI Mode ---
    if model:
        try:
            response = model.generate_content(user_message)
            return jsonify({"reply": response.text})
        except Exception as e:
            print("⚠️ Gemini error:", e)

    # --- Offline Fallback Mode ---
    fallback_responses = {
        "hello": "👋 Hi there! I'm Kisaanly Bot — your smart farming assistant.",
        "hi": "Hey farmer 🌾! How can I help you today?",
        "weather": "🌦️ You can check the Weather Advisory tool for accurate updates.",
        "disease": "🧪 Try using our Crop Disease Detector for identifying leaf problems.",
        "fertilizer": "💧 Visit the Fertilizer & Crop Recommendation tool for guidance.",
        "price": "📈 The Market Price Predictor can help you with that!",
        "scheme": "🏛️ You can explore latest government subsidies in the 'Gov Subsidy' section.",
        "default": "🤖 I’m here to assist you with crops, weather, fertilizers, and more!"
    }

    # Match user input to keyword
    reply = next((v for k, v in fallback_responses.items() if k in user_message), fallback_responses["default"])
    return jsonify({"reply": reply})


# --- Run App ---
if __name__ == '__main__':
    # Setting host='0.0.0.0' makes it accessible externally if needed
    app.run(debug=True, host='0.0.0.0')
