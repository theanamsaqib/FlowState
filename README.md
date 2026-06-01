# FlowState

AI-powered focus monitoring and behavioral analytics platform built using React, MediaPipe Face Landmarker, FastAPI, and Machine Learning.

## Overview

FlowState analyzes user attention in real time through webcam-based facial landmark tracking. The system monitors eye movements, blink patterns, and head orientation to generate a dynamic focus score and classify attention states throughout a study session.

The platform visualizes behavioral metrics through a live analytics dashboard and generates session summaries that can be used for future machine learning model training.

---

## Features

### Computer Vision

* Real-time Face Mesh Tracking (468 facial landmarks)
* Eye Aspect Ratio (EAR) Analysis
* Bilateral Eye Tracking
* Blink Detection & Blink Rate Monitoring
* Head Pose Estimation

### Focus Analytics

* Dynamic Focus Score Generation
* Focus State Classification

  * Focused
  * Neutral
  * Distracted
* Live Focus Trend Visualization
* Session Analytics Dashboard

### Session Insights

* Average Focus Score
* Peak Focus Score
* Minimum Focus Score
* Total Blinks
* Session Duration
* Distraction Windows

### Data & ML

* Behavioral Data Collection Pipeline
* CSV Export Support
* FastAPI Backend Integration
* ML Classification Ready

---

## Tech Stack

### Frontend

* React
* Vite
* MediaPipe Face Landmarker
* React Webcam
* Recharts

### Backend

* FastAPI
* Python

### Future ML Stack

* Pandas
* NumPy
* Scikit-Learn
* XGBoost

---

## Project Structure

```bash
FlowState/
│
├── frontend/
│   ├── src/
│   ├── public/
│   └── package.json
│
├── backend/
│   ├── app/
│   ├── main.py
│   └── requirements.txt
│
├── screenshots/
│   ├── landing.png
│   ├── dashboard.png
│   ├── analytics.png
│   └── session-summary.png
│
├── README.md
└── .gitignore
```

---

## Screenshots

### Landing Page
<img width="811" height="646" alt="landing" src="https://github.com/user-attachments/assets/d975529f-f325-4bae-a09f-d968fd428f82" />


### Real-Time Tracking Dashboard
<img width="1713" height="916" alt="dashboard" src="https://github.com/user-attachments/assets/e629b535-18d0-4f0b-ab54-183bd7387a1b" />


### Focus Analytics
<img width="1326" height="651" alt="analytics" src="https://github.com/user-attachments/assets/d2fe5df4-c3fe-4486-b4ff-116fbb814e56" />


### Session Summary
<img width="1004" height="652" alt="session-summary" src="https://github.com/user-attachments/assets/cb248ccd-9fe5-49b4-bc8a-602e23eaeeac" />


---

## Installation

### Clone Repository

```bash
git clone https://github.com/theanamsaqib/FlowState.git
cd FlowState
```

---

## Frontend Setup

Navigate to frontend directory:

```bash
cd frontend
```

Install dependencies:

```bash
npm install
```

Run frontend:

```bash
npm run dev
```

Frontend will start on:

```bash
http://localhost:5173
```

---

## Backend Setup

Open a new terminal:

```bash
cd backend
```

Create virtual environment:

### Windows

```bash
python -m venv venv
venv\Scripts\activate
```

### Mac/Linux

```bash
python3 -m venv venv
source venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run FastAPI server:

```bash
uvicorn app.main:app --reload
```

Backend will start on:

```bash
http://localhost:8000
```

---

## Usage

1. Start FastAPI backend
2. Start React frontend
3. Open browser at:

```bash
http://localhost:5173
```

4. Click **Start Session**
5. Allow webcam permissions
6. Monitor real-time focus analytics
7. End session to view summary and export CSV

---

## System Architecture

```text
Webcam Feed
      │
      ▼
MediaPipe Face Landmarker
      │
      ▼
Facial Landmark Extraction
      │
      ├── Eye Tracking
      ├── Blink Detection
      └── Head Pose Estimation
      │
      ▼
Focus Scoring Engine
      │
      ▼
Focus State Classification
      │
      ▼
Analytics Dashboard
      │
      ▼
Session Summary & CSV Export
      │
      ▼
Machine Learning Pipeline
```

## Author

**Anam Saqib**

Computer Vision • Full Stack Development • Machine Learning
