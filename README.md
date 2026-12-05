# CropGuard AI

AI-powered Maize and Cotton leaf disease detection with a React + Vite frontend and a FastAPI + TensorFlow backend.

## Prerequisites

- **Node.js** (v18+ or v20+)
- **Python 3.11** (recommended, as TensorFlow requires Python 3.9–3.12)

---

## Quick Start (Windows)

After cloning the repository, open the project folder and double-click **`Start-CropGuard.bat`**.

On first run it automatically:
1. Installs Node.js packages (`npm install`) if `node_modules` is missing
2. Creates a `.venv` and installs Python packages (`backend/requirements.txt`) if needed
3. Starts the AI backend on `http://127.0.0.1:8000`
4. Starts the frontend on `http://localhost:5173` and opens it in your browser

*(Wait ~10–15 seconds on first startup for TensorFlow to load the three `.keras` models.)*

---

## Manual Setup (Windows / macOS / Linux)

### 1. Clone the repository
```bash
git clone <your-repo-url>
cd CropGuard-AI
```

### 2. Backend setup (Terminal 1)
```bash
# Windows
py -3.11 -m venv .venv
.venv\Scripts\activate

# macOS / Linux
# python3 -m venv .venv
# source .venv/bin/activate

pip install -r backend/requirements.txt
uvicorn backend.main:app --host 127.0.0.1 --port 8000
```
Verify backend health at `http://127.0.0.1:8000/health` (Wait until `"status": "healthy"` appears).

### 3. Frontend setup (Terminal 2)
```bash
npm install
npm run dev
```
Open **`http://localhost:5173/`** in your browser.

---

## Common Issues & Fixes

- **Frontend says `"Cannot connect to the AI backend"`:**
  Make sure Terminal 1 (`uvicorn backend.main:app --host 127.0.0.1 --port 8000`) is still running and wait 10–15 seconds for the models to load.
- **`Found another Vite dev process` when running `npm run dev`:**
  Close the previous terminal running Vite (or kill lingering `node` processes) before running `npm run dev` again.
- **GitHub push / clone size:**
  Trained models in `models/` (~75 MB total) are included so you can run inference immediately without downloading training datasets (`dataset/` and `cifar-10-batches-py/` are ignored in `.gitignore`).
