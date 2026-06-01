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

```md
![Landing Page](screenshots/landing.png)
```

### Real-Time Tracking Dashboard

```md
![Dashboard](screenshots/dashboard.png)
```

### Focus Analytics

```md
![Analytics](screenshots/analytics.png)
```

### Session Summary

```md
![Session Summary](screenshots/session-summary.png)
```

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
