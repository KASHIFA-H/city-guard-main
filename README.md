# CityGuard: AI-Powered Civic Issue Management

CityGuard is a modern municipal portal designed to bridge the gap between citizens and local authorities. It leverages Machine Learning to prioritize infrastructure issues like road damage and streetlight failures, ensuring that critical problems receive immediate attention.

## 🚀 Key Features
- **Citizen Reporting**: Simple, intuitive portal for reporting roads, streetlights, and sanitation issues.
- **AI Severity Analysis**: Automatically classifies and prioritizes complaints based on description and historical data.
- **Authority Dashboard**: Real-time overview of city-wide issues with smart filtering (High Risk, Pending, etc.).
- **Predictive Analytics**: Integrated ML models to predict infrastructure failure risks.
- **Case Management**: Secure, audited workflow for government officials to update and resolve cases.

## 🛠️ Tech Stack
- **Backend**: Python (Flask)
- **Frontend**: HTML5, Vanilla CSS3 (Glassmorphism UI), JavaScript (ES6)
- **Database**: SQLite3
- **Intelligence**: Scikit-learn (Random Forest Models), Local LLM (Ollama)

## 📦 Installation & Setup

### 1. Clone the Repository
```bash
git clone https://github.com/Barath3004/City-Guard.git
cd City-Guard
```

### 2. Create a Virtual Environment
```bash
python -m venv venv
# Windows
venv\Scripts\activate
# Linux/macOS
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Initialize the Database
This project uses SQLite. Run the initialization script to set up the tables and create the default admin account.
```bash
python init_db.py
```
*   **Admin Email**: `admin@gov.in`
*   **Admin Password**: `admin123`

### 5. Start the Application
```bash
python app.py
```
The application will be accessible at `http://127.0.0.1:5000`.

## 📂 Project Structure
- `/datasets`: CSV data used for training and testing ML models.
- `/models`: Pre-trained Scikit-learn models for anomaly detection.
- `/static`: Professional UI assets (CSS/JS/Images).
- `/templates`: Modular Jinja2 HTML templates.
- `init_db.py`: Database schema and seed script.

## ⚖️ License
Distributed under the MIT License. See `LICENSE` for more information.
