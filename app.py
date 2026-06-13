from flask import Flask, render_template, request, redirect, url_for, flash, session
import sqlite3
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename
from functools import wraps
import pandas as pd
import joblib
import os
import google.generativeai as genai
from concurrent.futures import ThreadPoolExecutor
import time

# =============================
# INIT
# =============================
app = Flask(__name__)
app.secret_key = 'cityguard_super_secret_key'
DATABASE = 'database.db'
UPLOAD_FOLDER = 'static/images/uploads'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif'}
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# =============
# MODELS
# =============
def load_model(path):
    if os.path.exists(path):
        return joblib.load(path)
    else:
        print(f"⚠ Model not found: {path}")
        return None

# Use relative paths for better portability
road_model = load_model(os.path.join("models", "road", "road_random_forest.pkl"))
streetlight_model = load_model(os.path.join("models", "streetlight", "streetlight_model.pkl"))

# =============
# GEMINI CONFIG
# =============
import os
from dotenv import load_dotenv
import google.generativeai as genai

load_dotenv()

genai.configure(api_key=os.getenv("GEMINI_API_KEY"))
model = genai.GenerativeModel("gemini-1.5-flash")
# Using gemini-flash-latest for better availability and quota handling
llm_model = genai.GenerativeModel('gemini-flash-latest')

# =============================
# DB
# =============================
def get_db():
    conn = sqlite3.connect(DATABASE)
    conn.row_factory = sqlite3.Row
    return conn

# =============================
# GEMINI LLM
# =============================
def analyze_severity(text):
    prompt = f"""
Classify severity of this municipal complaint:
"{text}"

Give output in EXACTLY this format:
Severity: <High/Medium/Low>
Reason: <short 1-sentence reason>
"""

    try:
        response = llm_model.generate_content(prompt)
        output = response.text.strip()

        # Extract severity + reason
        severity = "Low"
        reason = "Could not determine"

        for line in output.split("\n"):
            if "Severity" in line:
                severity = line.split(":")[-1].strip()
            elif "Reason" in line:
                reason = line.split(":")[-1].strip()
        
        # Normalize severity
        if "High" in severity: severity = "High"
        elif "Medium" in severity: severity = "Medium"
        else: severity = "Low"

        return {"severity": severity, "reason": reason}
    except Exception as e:
        print(f"❌ Gemini Severity Error: {e}")
        return {"severity": "Medium", "reason": "AI analysis unavailable"}

def generate_prediction_explanation(asset_type, data, risk_level):
    # Add a small delay for Free Tier API limits (RPM)
    time.sleep(1)
    
    prompt = f"""
Analyze this {asset_type} data and explain why the AI predicted a {risk_level} risk level.
Data: {data}
Provide a concise, 1-sentence explanation for a municipal official.
"""
    try:
        response = llm_model.generate_content(prompt)
        explanation = response.text.strip()
        
        if not explanation:
            return "AI model returned an empty explanation."
            
        return explanation

    except Exception as e:
        print(f"❌ Gemini Explanation Error: {e}")
        return f"Explanation temporary unavailable (API Limit or Error)."

# =============================
# LOGIN DECORATOR
# =============================
def login_required(role=None):
    def decorator(f):
        @wraps(f)
        def decorated_function(*args, **kwargs):
            if 'user_id' not in session:
                flash('Please log in first.', 'warning')
                return redirect(url_for('public_login'))
            if role and session.get('role') != role:
                flash('Unauthorized.', 'danger')
                return redirect(url_for('home'))
            return f(*args, **kwargs)
        return decorated_function
    return decorator

# =============================
# STATIC PAGES (FIXED ERROR 🔥)
# =============================
@app.route('/')
def home():
    return render_template('index.html')

@app.route('/about')
def about():
    return render_template('about.html')

@app.route('/services')
def services():
    return render_template('services.html')

@app.route('/guidelines')
def guidelines():
    return render_template('guidelines.html')

@app.route('/contact')
def contact():
    return render_template('contact.html')

@app.route('/privacy')
def privacy():
    return render_template('privacy.html')

# =============================
# AUTH
# =============================
@app.route('/login', methods=['GET', 'POST'])
def public_login():
    if request.method == 'POST':
        email = request.form.get('email')
        password = request.form.get('password')

        conn = get_db()
        user = conn.execute('SELECT * FROM Users WHERE email=?', (email,)).fetchone()
        conn.close()

        if user and check_password_hash(user['password'], password):
            session['user_id'] = user['id']
            session['role'] = user['role']
            session['fullname'] = user['fullname']

            if user['role'] == 'admin':
                return redirect(url_for('admin_dashboard'))
            return redirect(url_for('public_dashboard'))

        flash("Invalid credentials", "danger")

    return render_template('public_login.html')

@app.route('/admin_login', methods=['GET', 'POST'])
def admin_login():
    if request.method == 'POST':
        email = request.form.get('email')
        password = request.form.get('password')

        conn = get_db()
        user = conn.execute('SELECT * FROM Users WHERE email=? AND role=?', (email, 'admin')).fetchone()
        conn.close()

        if user and check_password_hash(user['password'], password):
            session['user_id'] = user['id']
            session['role'] = user['role']
            session['fullname'] = user['fullname']
            return redirect(url_for('admin_dashboard'))

        flash("Unauthorized attempt or invalid credentials", "danger")

    return render_template('admin_login.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        fullname = request.form.get('fullname')
        email = request.form.get('email')
        password = generate_password_hash(request.form.get('password'))

        try:
            conn = get_db()
            conn.execute(
                'INSERT INTO Users (fullname,email,password,role) VALUES (?,?,?,?)',
                (fullname, email, password, 'public')
            )
            conn.commit()
            conn.close()
            flash("Registered successfully", "success")
            return redirect(url_for('public_login'))
        except:
            flash("Email already exists", "danger")

    return render_template('register.html')

@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('home'))

# =============================
# DASHBOARDS
# =============================
@app.route('/public_dashboard')
@login_required('public')
def public_dashboard():
    conn = get_db()
    complaints = conn.execute(
        'SELECT * FROM Complaints WHERE user_id=? ORDER BY created_at DESC',
        (session['user_id'],)
    ).fetchall()
    conn.close()

    total_complaints = len(complaints)
    active_count = sum(1 for c in complaints if c['status'] in ['Submitted', 'In Progress'])
    resolved_count = sum(1 for c in complaints if c['status'] == 'Resolved')

    return render_template('public_dashboard.html', 
                          total_complaints=total_complaints,
                          active_count=active_count,
                          resolved_count=resolved_count)

@app.route('/admin_dashboard')
@login_required('admin')
def admin_dashboard():
    conn = get_db()
    complaints = conn.execute('SELECT status, priority FROM Complaints').fetchall()
    conn.close()

    stats = {
        'total': len(complaints),
        'pending': sum(1 for c in complaints if c['status'] == 'Submitted'),
        'in_progress': sum(1 for c in complaints if c['status'] == 'In Progress'),
        'high_priority': sum(1 for c in complaints if c['priority'] == 'High')
    }

    return render_template('admin_dashboard.html', stats=stats)

@app.route('/how_it_works')
def how_it_works():
    return render_template('how_it_works.html')

@app.route('/admin_complaints')
@login_required('admin')
def admin_complaints():
    filter_val = request.args.get('filter', 'all')
    conn = get_db()
    
    if filter_val == 'Pending':
        complaints = conn.execute('''
            SELECT c.*, u.fullname 
            FROM Complaints c
            JOIN Users u ON c.user_id = u.id
            WHERE c.status = "Submitted" 
            ORDER BY c.created_at DESC
        ''').fetchall()
    elif filter_val == 'InProgress':
        complaints = conn.execute('''
            SELECT c.*, u.fullname 
            FROM Complaints c
            JOIN Users u ON c.user_id = u.id
            WHERE c.status = "In Progress" 
            ORDER BY c.created_at DESC
        ''').fetchall()
    elif filter_val == 'High':
        complaints = conn.execute('''
            SELECT c.*, u.fullname 
            FROM Complaints c
            JOIN Users u ON c.user_id = u.id
            WHERE c.priority = "High" 
            ORDER BY c.created_at DESC
        ''').fetchall()
    else:
        complaints = conn.execute('''
            SELECT c.*, u.fullname 
            FROM Complaints c
            JOIN Users u ON c.user_id = u.id
            ORDER BY c.created_at DESC
        ''').fetchall()
    
    conn.close()
    return render_template('admin_complaints.html', complaints=complaints, filter_val=filter_val)

def allowed_file(filename):
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

# =============================
# COMPLAINT (LLM)
# =============================
@app.route('/submit_complaint', methods=['GET', 'POST'])
@login_required('public')
def submit_complaint():
    if request.method == 'POST':
        comp_type = request.form.get('complaint_type')
        location = request.form.get('location')
        description = request.form.get('description')

        
        # Handle Image Upload
        image_path = None
        if 'image' in request.files:
            file = request.files['image']
            if file and file.filename != '' and allowed_file(file.filename):
                filename = secure_filename(file.filename)
                # Add unique identifier to avoid overwrites
                import uuid
                filename = f"{uuid.uuid4().hex}_{filename}"
                file.save(os.path.join(app.config['UPLOAD_FOLDER'], filename))
                image_path = filename

        result = analyze_severity(description)

        conn = get_db()
        conn.execute('''
            INSERT INTO Complaints 
            (user_id, complaint_type, location, description, image_path, status, priority, remarks)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        ''', (
            session['user_id'],
            comp_type,
            location,
            description,
            image_path,
            'Submitted',
            result['severity'],
            result['reason']
        ))

        conn.commit()
        conn.close()

        flash("Complaint submitted with priority assigned!", "success")
        return redirect(url_for('public_dashboard'))

    return render_template('submit_complaint.html')

# =============================
# MANAGE COMPLAINT
# =============================
@app.route('/manage_complaint/<int:id>', methods=['GET', 'POST'])
@login_required('admin')
def manage_complaint(id):
    conn = get_db()
    
    if request.method == 'POST':
        status = request.form.get('status')
        
        conn.execute('''
            UPDATE Complaints 
            SET status = ?
            WHERE id = ?
        ''', (status, id))
        conn.commit()
        conn.close()
        
        flash("Case updated successfully!", "success")
        return redirect(url_for('manage_complaint', id=id))

    complaint = conn.execute('''
        SELECT c.*, u.fullname, u.email 
        FROM Complaints c
        JOIN Users u ON c.user_id = u.id
        WHERE c.id = ?
    ''', (id,)).fetchone()
    conn.close()

    if not complaint:
        flash("Complaint not found.", "danger")
        return redirect(url_for('admin_dashboard'))

    return render_template('manage_complaint.html', complaint=complaint)

# =============================
# TRACK
# =============================
@app.route('/track_complaints')
@login_required('public')
def track_complaints():
    conn = get_db()
    complaints = conn.execute('''
        SELECT c.*, u.fullname 
        FROM Complaints c
        JOIN Users u ON c.user_id = u.id
        WHERE c.user_id=? 
        ORDER BY c.created_at DESC
    ''', (session['user_id'],)).fetchall()
    conn.close()

    return render_template('track_complaints.html', complaints=complaints)

# =============================
# STREETLIGHT PREDICTION
# =============================
@app.route('/predict_streetlight')
@login_required('admin')
def predict_streetlight():

    if streetlight_model is None:
        flash("Streetlight model not found!", "danger")
        return redirect(url_for('admin_dashboard'))

    mock_data = [
# 🔴 FAIL
{"id":"S01","Age":20,"Pole_Type":"Wood","Lamp_Type":"Halogen","Wattage":300,"Height_of_Pole_m":7,"Failure_Count_past_year":10,"Last_Maintenance_Date":"2022-01-01","Maintenance_Frequency_months":12,"Maintenance_Type":"Corrective","Complaint_Count_last_6_months":8,"User_Reported_Severity_1to5":5,"Time_Since_Last_Maintenance_days":500,"Usage_hours_per_day":16,"Area_Type":"Industrial"},

{"id":"S02","Age":18,"Pole_Type":"Steel","Lamp_Type":"Halogen","Wattage":250,"Height_of_Pole_m":8,"Failure_Count_past_year":8,"Last_Maintenance_Date":"2022-06-01","Maintenance_Frequency_months":10,"Maintenance_Type":"Corrective","Complaint_Count_last_6_months":6,"User_Reported_Severity_1to5":4,"Time_Since_Last_Maintenance_days":400,"Usage_hours_per_day":14,"Area_Type":"Urban"},

# 🟢 HEALTHY
{"id":"S03","Age":2,"Pole_Type":"Steel","Lamp_Type":"LED","Wattage":60,"Height_of_Pole_m":9,"Failure_Count_past_year":0,"Last_Maintenance_Date":"2025-01-01","Maintenance_Frequency_months":3,"Maintenance_Type":"Routine","Complaint_Count_last_6_months":0,"User_Reported_Severity_1to5":1,"Time_Since_Last_Maintenance_days":10,"Usage_hours_per_day":8,"Area_Type":"Residential"},

{"id":"S04","Age":3,"Pole_Type":"Steel","Lamp_Type":"LED","Wattage":80,"Height_of_Pole_m":10,"Failure_Count_past_year":1,"Last_Maintenance_Date":"2024-12-01","Maintenance_Frequency_months":4,"Maintenance_Type":"Routine","Complaint_Count_last_6_months":1,"User_Reported_Severity_1to5":2,"Time_Since_Last_Maintenance_days":20,"Usage_hours_per_day":9,"Area_Type":"Residential"},

# mixed
{"id":"S05","Age":12,"Pole_Type":"Wood","Lamp_Type":"Fluorescent","Wattage":150,"Height_of_Pole_m":8,"Failure_Count_past_year":5,"Last_Maintenance_Date":"2023-01-01","Maintenance_Frequency_months":8,"Maintenance_Type":"Corrective","Complaint_Count_last_6_months":3,"User_Reported_Severity_1to5":3,"Time_Since_Last_Maintenance_days":200,"Usage_hours_per_day":12,"Area_Type":"Urban"},

{"id":"S06","Age":1,"Pole_Type":"Steel","Lamp_Type":"LED","Wattage":50,"Height_of_Pole_m":9,"Failure_Count_past_year":0,"Last_Maintenance_Date":"2025-02-01","Maintenance_Frequency_months":3,"Maintenance_Type":"Routine","Complaint_Count_last_6_months":0,"User_Reported_Severity_1to5":1,"Time_Since_Last_Maintenance_days":5,"Usage_hours_per_day":7,"Area_Type":"Residential"}
]

    results = []
    start_time = time.time()

    def process_item(item):
        df = pd.DataFrame([item])
        df_proc = df.drop(columns=['id'])
        df_proc = pd.get_dummies(df_proc)
        if hasattr(streetlight_model, 'feature_names_in_'):
            df_proc = df_proc.reindex(columns=streetlight_model.feature_names_in_, fill_value=0)
            
        prob = streetlight_model.predict_proba(df_proc)[0][1]
        risk_level = "Likely to Fail" if prob >= 0.50 else "Stable"
        
        if risk_level == "Likely to Fail":
            explanation = generate_prediction_explanation("streetlight", item, risk_level)
        else:
            explanation = "Asset is operating normally. No immediate maintenance required."

        return {
            "id": item["id"],
            "status": risk_level,
            "prob": round(prob * 100, 2),
            "explanation": explanation
        }

    # Use max_workers=1 to stay within Free Tier API limits
    with ThreadPoolExecutor(max_workers=1) as executor:
        results = list(executor.map(process_item, mock_data))

    print(f"✅ Streetlight processing completed in {time.time() - start_time:.2f}s")
    return render_template("predict_streetlight.html", results=results)

# =============================
# ROAD PREDICTION
# =============================
@app.route('/predict_road')
@login_required('admin')
def predict_road():

    if road_model is None:
        flash("Road model not found!", "danger")
        return redirect(url_for('admin_dashboard'))

   
    mock_data = [
# 🔴 FAIL CASES
{
"id": "R01",
"road_age_years": 40,
"road_length_km": 10,
"avg_daily_vehicles": 20000,
"total_complaints": 300,
"recent_complaints_6months": 120,
"complaint_severity_avg": 5,
"Months_Since_Last_Inspection": 90,
"zone": "Urban",
"road_type": "Highway",
"road_material": "Asphalt",
"traffic_load": "High",
"rainfall_level": "High",
"water_logging_frequency": "Frequent",
"maintenance_frequency": "Rare",
"maintenance_quality": "Poor",
"reported_issues": "Cracks",
"current_condition": "Average"
},
{
"id": "R02",
"road_age_years": 35,
"road_length_km": 8,
"avg_daily_vehicles": 18000,
"total_complaints": 250,
"recent_complaints_6months": 100,
"complaint_severity_avg": 4,
"Months_Since_Last_Inspection": 80,
"zone": "Urban",
"road_type": "Highway",
"road_material": "Concrete",
"traffic_load": "High",
"rainfall_level": "High",
"water_logging_frequency": "Frequent",
"maintenance_frequency": "Rare",
"maintenance_quality": "Poor",
"reported_issues": "Potholes",
"current_condition": "Poor"
},

# 🟢 HEALTHY CASES
{
"id": "R03",
"road_age_years": 5,
"road_length_km": 3,
"avg_daily_vehicles": 2000,
"total_complaints": 5,
"recent_complaints_6months": 1,
"complaint_severity_avg": 1,
"Months_Since_Last_Inspection": 5,
"zone": "Rural",
"road_type": "Street",
"road_material": "Concrete",
"traffic_load": "Low",
"rainfall_level": "Low",
"water_logging_frequency": "Rare",
"maintenance_frequency": "Frequent",
"maintenance_quality": "Good",
"reported_issues": "None",
"current_condition": "Good"
},
{
"id": "R04",
"road_age_years": 8,
"road_length_km": 4,
"avg_daily_vehicles": 3000,
"total_complaints": 10,
"recent_complaints_6months": 2,
"complaint_severity_avg": 2,
"Months_Since_Last_Inspection": 10,
"zone": "Suburban",
"road_type": "Street",
"road_material": "Concrete",
"traffic_load": "Medium",
"rainfall_level": "Medium",
"water_logging_frequency": "Rare",
"maintenance_frequency": "Regular",
"maintenance_quality": "Good",
"reported_issues": "Minor cracks",
"current_condition": "Good"
},

# mix more
{
"id": "R05",
"road_age_years": 25,
"road_length_km": 6,
"avg_daily_vehicles": 12000,
"total_complaints": 150,
"recent_complaints_6months": 60,
"complaint_severity_avg": 4,
"Months_Since_Last_Inspection": 60,
"zone": "Urban",
"road_type": "Highway",
"road_material": "Asphalt",
"traffic_load": "High",
"rainfall_level": "High",
"water_logging_frequency": "Frequent",
"maintenance_frequency": "Rare",
"maintenance_quality": "Poor",
"reported_issues": "Potholes",
"current_condition": "Average"
},
{
"id": "R06",
"road_age_years": 3,
"road_length_km": 2,
"avg_daily_vehicles": 1000,
"total_complaints": 2,
"recent_complaints_6months": 0,
"complaint_severity_avg": 1,
"Months_Since_Last_Inspection": 2,
"zone": "Rural",
"road_type": "Street",
"road_material": "Concrete",
"traffic_load": "Low",
"rainfall_level": "Low",
"water_logging_frequency": "Rare",
"maintenance_frequency": "Frequent",
"maintenance_quality": "Good",
"reported_issues": "None",
"current_condition": "Good"
}
]

    results = []
    start_time = time.time()

    def process_road_item(item):
        df = pd.DataFrame([item])
        df_proc = df.drop(columns=['id'])
        df_proc = pd.get_dummies(df_proc)
        if hasattr(road_model, 'feature_names_in_'):
            df_proc = df_proc.reindex(columns=road_model.feature_names_in_, fill_value=0)
            
        prob = road_model.predict_proba(df_proc)[0][1]
        risk_level = "Likely to Fail" if prob >= 0.50 else "Stable"

        if risk_level == "Likely to Fail":
            explanation = generate_prediction_explanation("road", item, risk_level)
        else:
            explanation = "Road is in optimal condition. No immediate repairs needed."

        return {
            "id": item["id"],
            "status": risk_level,
            "prob": round(prob * 100, 2),
            "explanation": explanation
        }

    # Use max_workers=1 to stay within Free Tier API limits
    with ThreadPoolExecutor(max_workers=1) as executor:
        results = list(executor.map(process_road_item, mock_data))

    print(f"✅ Road processing completed in {time.time() - start_time:.2f}s")
    return render_template("predict_road.html", results=results)

# =============================
# RUN
# =============================
if __name__ == '__main__':
    app.run(debug=True)