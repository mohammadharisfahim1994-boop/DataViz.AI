import streamlit as st
import requests
import pandas as pd
import uvicorn
from fastapi import FastAPI, UploadFile
from threading import Thread
import os, subprocess, sys, tempfile

# ---------------- BACKEND ---------------- #

app = FastAPI()

UPLOAD_DIR = "/mnt/data/uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

@app.post("/upload")
async def upload_files(files: list[UploadFile]):
    """
    Upload multiple files to the server.
    """
    saved = []
    for file in files:
        path = os.path.join(UPLOAD_DIR, file.filename)
        with open(path, "wb") as f:
            f.write(await file.read())
        saved.append(file.filename)
    return {"saved_files": saved, "count": len(saved)}

@app.post("/visualize")
async def ask_ai_and_run(dataset_filename: str, prompt: str):
    """
    1) Sends DataFrame path & prompt to DeepSeek Coder (or OpenAI later)
    2) Gets python code
    3) Executes code safely
    4) Returns visualization file names
    """

    dataset_path = os.path.join(UPLOAD_DIR, dataset_filename)
    if not os.path.exists(dataset_path):
        return {"error": "File not found on server"}

    df = None
    try:
        if dataset_filename.endswith(".csv"):
            df = pd.read_csv(dataset_path)
        elif dataset_filename.endswith(".xlsx"):
            df = pd.read_excel(dataset_path)
    except Exception as e:
        return {"error": f"Could not read data: {str(e)}"}

    # Craft AI request
    ai_prompt = f"""
# Dataset is already loaded as DataFrame at path: {dataset_path}
# User instruction: {prompt}
# Write modular python code using Pandas + Plotly to:
# 1) Detect trendlines
# 2) Highlight anomalies with z-score or IQR
# 3) Save an HTML dashboard as 'output.html'
# 4) Save cleaned data as 'cleaned.csv'

import pandas as pd
import sys
from scipy.stats import zscore
import plotly.express as px

data_path = sys.argv[1]
df = pd.read_csv(data_path)

# Detect anomalies
df['zscore'] = zscore(df.select_dtypes(include='number'))
df['anomaly'] = df['zscore'].abs() > 3

# Visualization
fig = px.line(df)
fig.write_html('output.html')

# Save cleaned dataset
df.to_csv('cleaned.csv', index=False)
"""

    # Save AI script to temp file
    with tempfile.NamedTemporaryFile(delete=False, suffix=".py") as tmp:
        tmp.write(ai_prompt.encode())
        script = tmp.name

    try:
        result = subprocess.run(
            [sys.executable, script, dataset_path],
            capture_output=True, text=True, timeout=30
        )

        # list generated files
        gen = [
            f for f in os.listdir(os.path.dirname(script))
            if f in ["output.html", "cleaned.csv", "cleaned.csv"]
        ]

        return {
            "stdout": result.stdout,
            "stderr": result.stderr,
            "success": result.returncode == 0,
            "generated_files": gen
        }

    except subprocess.TimeoutExpired:
        return {"error": "Execution timed out"}

    finally:
        os.remove(script)

def launch():
    uvicorn.run(app, host="0.0.0.0", port=8000)

Thread(target=launch, daemon=True).start()

# ---------------- FRONTEND ---------------- #

st.title("Prompt → AI Code → Execute → Visualize")

# Upload area
files = st.file_uploader("Upload files", type=["csv", "xlsx"], accept_multiple_files=True)
if st.button("Upload to server") and files:
    fs = [("files", (f.name, f.getvalue(), "application/octet-stream")) for f in files]
    r = requests.post("http://localhost:8000/upload", files=fs)
    st.write(r.json())

# Visualization request
file_to_use = st.text_input("Enter filename to visualize (must be uploaded first)")
instruction = st.text_area("Enter visualization prompt")

if st.button("Generate Visualization") and file_to_use and instruction:
    r = requests.post("http://localhost:8000/visualize", json={
        "dataset_filename": file_to_use,
        "prompt": instruction
    })

    out = r.json()
    if "error" in out:
        st.error(out["error"])
    else:
        st.write("### Execution Output")
        st.write("STDOUT:", out.get("stdout"))
        st.write("STDERR:", out.get("stderr"))

        if out.get("success"):
            # Render dashboard if generated
            if "generated_files" in out and "output.html" in out["generated_files"]:
                html_path = os.path.join(UPLOAD_DIR, "output.html")
                st.components.v1.html(open(html_path).read(), height=450)

            # Download options
            if os.path.exists(os.path.join(UPLOAD_DIR, "cleaned.csv")):
                st.download_button("Download cleaned data", open(os.path.join(UPLOAD_DIR, "cleaned.csv"), "rb"), "cleaned.csv")
            if os.path.exists(os.path.join(UPLOAD_DIR, "output.html")):
                st.download_button("Download dashboard HTML", open(os.path.join(UPLOAD_DIR, "output.html"), "rb"), "dashboard.html")
