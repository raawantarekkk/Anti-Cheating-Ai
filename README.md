# 🛡️ Anti-Cheating AI Microservice

A production-ready FastAPI microservice that detects cheating behavior in exam video frames using computer vision (MediaPipe + YOLOv8).

## What It Detects
| Signal | How |
|---|---|
| Multiple faces | MediaPipe Face Detection |
| Suspicious head pose (left/right/up/down) | MediaPipe Face Mesh + solvePnP |
| Abnormal eye gaze | MediaPipe Iris landmarks |
| Phone presence | YOLOv8n (COCO class 67) |

---

## API Endpoints

### `GET /`
Service info and status.

### `GET /health`
Returns `{"status": "ok"}` — used by monitoring tools/load balancers.

### `POST /analyze`
Upload an image frame and receive a cheating analysis.

**Request:** `multipart/form-data`
- `file`: image file (JPEG, PNG, WebP, BMP)

**Response:**
```json
{
  "cheating": true,
  "reason": "looking_left_head",
  "details": {
    "face_count": 1,
    "head_pose": { "yaw": -28.5, "pitch": -3.2 },
    "gaze_direction": "center",
    "phone_detected": false
  },
  "processing_time_ms": 145.3
}
```

**Possible `reason` values:**
- `multiple_faces` — more than one person visible
- `no_face_detected` — no face visible
- `looking_left_head` / `looking_right_head` — head turned
- `looking_up_head` / `looking_down_head` — head tilted
- `looking_left_gaze` / `looking_right_gaze` — eyes looking away
- `looking_up_gaze` / `looking_down_gaze` — eyes looking away
- `phone_detected` — mobile phone visible

---

## 🖥️ Running Locally

### Option A: Virtual Environment (Recommended for development)

```bash
# 1. Create and activate virtual environment
python -m venv venv

# Windows
venv\Scripts\activate

# Linux / macOS
source venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Start the server
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

Open **http://localhost:8000/docs** for the interactive Swagger UI.

### Option B: Docker

```bash
# Build image
docker build -t anti-cheating .

# Run container
docker run -p 8000:8000 anti-cheating

# Test health
curl http://localhost:8000/health

# Test with a sample image
curl -X POST http://localhost:8000/analyze -F "file=@sample.jpg"
```

---

## ☁️ Cloud Deployment

### 🚂 Railway (Recommended — best for this project)

```bash
# 1. Install Railway CLI
npm install -g @railway/cli

# 2. Login
railway login

# 3. From project directory:
railway init
railway up
```

Or connect GitHub repo in the Railway dashboard → pick repo → Railway reads `railway.json` + `Dockerfile` automatically.

**Why Railway is best here:**
- Docker support out of the box
- No timeout issues on free tier (unlike Render's 15-min cold start)
- `$PORT` injected automatically
- Simple scaling

---

### 🌐 Render

1. Push to GitHub
2. Go to [render.com](https://render.com) → **New → Web Service**
3. Connect your GitHub repo
4. Choose **Docker** as runtime
5. Render reads `render.yaml` automatically
6. Click **Create Web Service**

---

### 🤗 Hugging Face Spaces

1. Create a new Space → choose **Docker** SDK
2. Push your code — HF reads `Dockerfile`
3. Change port in CMD if needed: some HF Spaces use port `7860`

---

## 📦 GitHub Push

```bash
git init
git add .
git commit -m "Initial production-ready commit"
git remote add origin https://github.com/YOUR_USERNAME/anti-cheating-ai.git
git branch -M main
git push -u origin main
```

---

## 📁 Project Structure

```
anticheating_anti/
├── app/
│   ├── __init__.py
│   ├── main.py              # FastAPI app + endpoints
│   ├── models.py            # Pydantic schemas
│   └── ai/
│       ├── __init__.py
│       ├── anti_cheating_ai.py   # Orchestrator
│       ├── face_detector.py      # MediaPipe face detection
│       ├── head_pose.py          # solvePnP head pose
│       ├── eye_gaze.py           # Iris gaze detection
│       └── phone_detector.py     # YOLOv8 phone detection
├── models/
│   └── .gitkeep             # yolov8n.pt auto-downloaded at runtime
├── requirements.txt
├── Dockerfile
├── .dockerignore
├── .gitignore
├── runtime.txt
├── railway.json
├── render.yaml
└── README.md
```

---

## ℹ️ Notes

- **YOLOv8 model**: `yolov8n.pt` (~6 MB) is auto-downloaded from Ultralytics on first run. No need to commit it.
- **Memory**: ~512 MB RAM minimum on cloud. Use Railway Starter plan or Render Standard.
- **CPU-only**: All inference runs on CPU. No GPU required.
- **Python**: 3.10 required.
