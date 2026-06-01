/**
 * FaceTracker — Real-time focus monitoring using webcam, MediaPipe face landmarks,
 * and eye aspect ratio (EAR) analysis. Tracks blink rate, head pose, and focus score,
 * then sends per-frame data to a local ML backend for classification.
 *
 * Screens: splash → tracking → summary
 */

// React core hooks + webcam feed + MediaPipe vision + local utilities
import { useEffect, useRef, useState } from "react";
import Webcam from "react-webcam";
import { FaceLandmarker, FilesetResolver } from "@mediapipe/tasks-vision";
import { calculateEAR } from "../utils/eyeMetrics";
import FocusGraph from "./FocusGraph";

function FaceTracker() {
  // DOM refs for webcam video feed and overlay canvas
  const webcamRef = useRef(null);
  const canvasRef = useRef(null);

  // UI screen state + MediaPipe model readiness flag
  const [screen, setScreen] = useState("splash");
  const [modelReady, setModelReady] = useState(false);

  // Blink tracking: total count and per-minute rate
  const [blinkCount, setBlinkCount] = useState(0);
  const [blinkRate, setBlinkRate] = useState(0);

  // Eye Aspect Ratio values per eye and averaged
  const [leftEARValue, setLeftEARValue] = useState(0);
  const [rightEARValue, setRightEARValue] = useState(0);
  const [earValue, setEarValue] = useState(0);

  // Derived eye and head state labels
  const [eyeState, setEyeState] = useState("Open");
  const [headPose, setHeadPose] = useState("Neutral");

  // Focus score (0–100) and human-readable focus label
  const [focusScore, setFocusScore] = useState(100);
  const [focusState, setFocusState] = useState("Focused");

  // Rolling history of focus scores for the graph + session metadata
  const [focusHistory, setFocusHistory] = useState([]);
  const [sessionStartTime, setSessionStartTime] = useState(null);
  const [sessionSummary, setSessionSummary] = useState(null);

  // ML backend prediction result and live session clock display
  const [mlPrediction, setMlPrediction] = useState(null);
  const [sessionDuration, setSessionDuration] = useState("0m 0s");

  // Persistent mutable refs that survive re-renders without causing them
  const allFocusScoresRef = useRef([]);       // full score history for session summary
  const rawFramesRef = useRef([]);            // per-second raw frame data for CSV export
  const eyeClosedRef = useRef(false);         // tracks whether eyes are currently closed
  const closedFramesRef = useRef(0);          // consecutive frames with eyes below threshold
  const blinkCooldownRef = useRef(0);         // timestamp of last registered blink
  const blinkTimestampsRef = useRef([]);      // rolling 60s window of blink timestamps
  const lastHistoryUpdateRef = useRef(0);     // throttle: last time history was recorded
  const trackingActiveRef = useRef(false);    // guards the rAF detection loop
  const faceLandmarkerRef = useRef(null);     // MediaPipe model instance
  const timerRef = useRef(null);              // interval handle for the session clock

  // Load the MediaPipe FaceLandmarker model once on mount (VIDEO mode for real-time use)
  useEffect(() => {
    const loadModel = async () => {
      const vision = await FilesetResolver.forVisionTasks(
        "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@latest/wasm"
      );
      faceLandmarkerRef.current = await FaceLandmarker.createFromOptions(vision, {
        baseOptions: {
          modelAssetPath:
            "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task",
        },
        runningMode: "VIDEO",
        numFaces: 1,
      });
      setModelReady(true);
    };
    loadModel();
  }, []);

  // Reset all session state, start the clock interval, then kick off frame detection
  const startSession = () => {
    if (!modelReady) return;
    const now = Date.now();
    setSessionStartTime(now);
    setScreen("tracking");
    trackingActiveRef.current = true;
    allFocusScoresRef.current = [];
    rawFramesRef.current = [];
    blinkTimestampsRef.current = [];
    eyeClosedRef.current = false;
    closedFramesRef.current = 0;
    blinkCooldownRef.current = 0;
    lastHistoryUpdateRef.current = 0;
    setBlinkCount(0); setBlinkRate(0);
    setFocusHistory([]); setMlPrediction(null);
    setFocusScore(100); setFocusState("Focused");

    timerRef.current = setInterval(() => {
      const elapsed = Date.now() - now;
      const m = Math.floor(elapsed / 60000);
      const s = Math.floor((elapsed % 60000) / 1000);
      setSessionDuration(`${m}m ${s}s`);
    }, 1000);

    setTimeout(() => startDetection(), 100);
  };

  // Runs a requestAnimationFrame loop that feeds each video frame to MediaPipe
  const startDetection = () => {
    const detect = () => {
      if (!trackingActiveRef.current) return;
      if (webcamRef.current?.video?.readyState === 4 && faceLandmarkerRef.current) {
        const results = faceLandmarkerRef.current.detectForVideo(
          webcamRef.current.video, performance.now()
        );
        drawLandmarks(results);
      }
      requestAnimationFrame(detect);
    };
    detect();
  };

  // Core per-frame handler: compute head pose, EAR, blink detection, focus score, then draw overlays
  const drawLandmarks = (results) => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    const W = canvas.width = 640;
    const H = canvas.height = 480;
    ctx.clearRect(0, 0, W, H);
    if (!results.faceLandmarks?.length) return;
    const landmarks = results.faceLandmarks[0];

    // Estimate head yaw from the horizontal offset of nose vs cheek midpoint
    const nose = landmarks[1];
    const leftCheek = landmarks[234];
    const rightCheek = landmarks[454];
    const offset = nose.x - (leftCheek.x + rightCheek.x) / 2;
    let currentHeadPose = "Neutral";
    if (offset > 0.02) currentHeadPose = "Left";
    else if (offset < -0.02) currentHeadPose = "Right";
    setHeadPose(currentHeadPose);

    // Six-point EAR landmark indices for each eye (standard MediaPipe mapping)
    const leftEye  = [landmarks[33],  landmarks[160], landmarks[158], landmarks[133], landmarks[153], landmarks[144]];
    const rightEye = [landmarks[362], landmarks[385], landmarks[387], landmarks[263], landmarks[373], landmarks[380]];

    // EAR thresholds and blink debounce settings
    const CLOSED_THRESHOLD = 0.20, OPEN_THRESHOLD = 0.23, MIN_CLOSED_FRAMES = 2, BLINK_COOLDOWN_MS = 200;
    const leftEAR = calculateEAR(leftEye);
    const rightEAR = calculateEAR(rightEye);
    const ear = (leftEAR + rightEAR) / 2;

    setLeftEARValue(leftEAR.toFixed(3));
    setRightEARValue(rightEAR.toFixed(3));
    setEarValue(ear.toFixed(3));
    setEyeState(ear < CLOSED_THRESHOLD ? "Closed" : "Open");

    // Blink detection: eye must close for MIN_CLOSED_FRAMES then reopen outside cooldown
    const now = Date.now();
    const isInCooldown = now - blinkCooldownRef.current < BLINK_COOLDOWN_MS;
    if (ear < CLOSED_THRESHOLD && !isInCooldown) {
      closedFramesRef.current += 1;
      if (closedFramesRef.current >= MIN_CLOSED_FRAMES) eyeClosedRef.current = true;
    }
    if (ear > OPEN_THRESHOLD && eyeClosedRef.current && !isInCooldown) {
      eyeClosedRef.current = false;
      closedFramesRef.current = 0;
      blinkCooldownRef.current = now;
      setBlinkCount((p) => p + 1);
      blinkTimestampsRef.current.push(now);
      blinkTimestampsRef.current = blinkTimestampsRef.current.filter((t) => now - t < 60000);
      setBlinkRate(blinkTimestampsRef.current.length);
    }

    // Compute focus score: deduct points for high blink rate, head turn, or closed eyes
    const currentBlinkRate = blinkTimestampsRef.current.length;
    let score = 100;
    if (currentBlinkRate > 25) score -= 30;
    else if (currentBlinkRate > 15) score -= 15;
    if (currentHeadPose !== "Neutral") score -= 20;
    if (ear < CLOSED_THRESHOLD) score -= 40;
    score = Math.max(0, score);
    setFocusScore(score);
    setFocusState(score >= 80 ? "Focused" : score >= 50 ? "Neutral" : "Distracted");

    // Throttle to once per second: record history, send frame to ML backend
    const currentTime = Date.now();
    if (currentTime - lastHistoryUpdateRef.current > 1000) {
      lastHistoryUpdateRef.current = currentTime;
      allFocusScoresRef.current.push(score);
      rawFramesRef.current.push({
        timestamp: currentTime,
        leftEAR: leftEAR.toFixed(3), rightEAR: rightEAR.toFixed(3),
        avgEAR: ear.toFixed(3), blinkRate: currentBlinkRate,
        headPose: currentHeadPose, focusScore: score,
        focusState: score >= 80 ? "Focused" : score >= 50 ? "Neutral" : "Distracted",
      });
      fetch("http://localhost:8000/predict", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ leftEAR: parseFloat(leftEAR.toFixed(3)), rightEAR: parseFloat(rightEAR.toFixed(3)),
          avgEAR: parseFloat(ear.toFixed(3)), blinkRate: currentBlinkRate, headPose: currentHeadPose, focusScore: score }),
      }).then((r) => r.json())
        .then((d) => { if (d.focusState) setMlPrediction({ state: d.focusState, confidence: d.topConfidence }); })
        .catch(() => {});
      setFocusHistory((prev) => { const u = [...prev, score]; if (u.length > 30) u.shift(); return u; });
    }

    // Draw all 468 face landmarks, highlight nose tip, and accent eye points
    for (const p of landmarks) {
      ctx.beginPath(); ctx.arc(W - p.x * W, p.y * H, 1.4, 0, 2 * Math.PI);
      ctx.fillStyle = "rgba(0,255,150,0.65)"; ctx.fill();
    }
    ctx.beginPath(); ctx.arc(W - nose.x * W, nose.y * H, 5, 0, 2 * Math.PI);
    ctx.fillStyle = "#ff4444"; ctx.fill();
    for (const p of [...leftEye, ...rightEye]) {
      ctx.beginPath(); ctx.arc(W - p.x * W, p.y * H, 2.5, 0, 2 * Math.PI);
      ctx.fillStyle = "#44aaff"; ctx.fill();
    }
    for (const p of [leftCheek, rightCheek]) {
      ctx.beginPath(); ctx.arc(W - p.x * W, p.y * H, 3, 0, 2 * Math.PI);
      ctx.fillStyle = "#ffdd44"; ctx.fill();
    }
  };

  // Stop detection loop, compute session summary stats, then navigate to summary screen
  const endSession = () => {
    trackingActiveRef.current = false;
    clearInterval(timerRef.current);
    const scores = allFocusScoresRef.current;
    if (!scores.length) { setScreen("splash"); return; }
    const durationMs = Date.now() - sessionStartTime;
    const dMin = Math.floor(durationMs / 60000), dSec = Math.floor((durationMs % 60000) / 1000);
    const avg = Math.round(scores.reduce((a, b) => a + b, 0) / scores.length);
    const summary = {
      duration: `${dMin}m ${dSec}s`, avgFocus: avg,
      maxFocus: Math.max(...scores), minFocus: Math.min(...scores),
      totalBlinks: blinkCount, distractionWindows: scores.filter((s) => s < 50).length,
      date: new Date().toLocaleString(),
    };

    setSessionSummary(summary);
    setScreen("summary");
    fetch("http://localhost:8000/session", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ date: summary.date, duration: summary.duration, avgFocus: avg,
        maxFocus: summary.maxFocus, minFocus: summary.minFocus, totalBlinks: blinkCount,
        distractionWindows: summary.distractionWindows }),
    }).catch(() => {});
    setTimeout(() => exportRawCSV(), 500);
  };

  // Export a summary-level CSV (one row per metric) for the ended session
  const exportCSV = () => {
    if (!sessionSummary) return;
    const rows = [["Metric","Value"],["Date",sessionSummary.date],["Duration",sessionSummary.duration],
      ["Avg Focus",sessionSummary.avgFocus],["Max Focus",sessionSummary.maxFocus],
      ["Min Focus",sessionSummary.minFocus],["Total Blinks",sessionSummary.totalBlinks],
      ["Distraction Windows",sessionSummary.distractionWindows]];
    const blob = new Blob([rows.map((r) => r.join(",")).join("\n")], { type: "text/csv" });
    const a = document.createElement("a"); a.href = URL.createObjectURL(blob);
    a.download = `flowstate-session-${Date.now()}.csv`; a.click();
  };

  // Export a per-second raw CSV with full EAR, blink, head pose, and focus data
  const exportRawCSV = () => {
    const frames = rawFramesRef.current; if (!frames.length) return;
    const headers = ["timestamp","leftEAR","rightEAR","avgEAR","blinkRate","headPose","focusScore","focusState"];
    const blob = new Blob([[headers.join(","), ...frames.map((f) => headers.map((h) => f[h]).join(","))].join("\n")], { type: "text/csv" });
    const a = document.createElement("a"); a.href = URL.createObjectURL(blob);
    a.download = `flowstate-raw-${Date.now()}.csv`; a.click();
  };

  // Derive accent colors and metrics array used throughout the tracking UI
  const stateColor = focusState === "Focused" ? "#00ff87" : focusState === "Neutral" ? "#fbbf24" : "#f87171";
  const mlColor = !mlPrediction ? "#555" : mlPrediction.state === "Focused" ? "#00ff87" : mlPrediction.state === "Neutral" ? "#fbbf24" : "#f87171";

  const metrics = [
    { label: "LEFT EAR", value: leftEARValue }, { label: "RIGHT EAR", value: rightEARValue },
    { label: "AVG EAR", value: earValue },       { label: "EYE STATE", value: eyeState },
    { label: "BLINKS", value: blinkCount },      { label: "BLINK RATE", value: `${blinkRate}/min` },
    { label: "HEAD POSE", value: headPose },     { label: "DURATION", value: sessionDuration },
  ];

  return (
    <>
      <style>{`
        @import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Syne:wght@400;700;800&display=swap');
        *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }
        html, body, #root { height: 100%; background: #050508; }

        @keyframes pulse { 0%,100%{opacity:1;transform:scale(1)} 50%{opacity:0.4;transform:scale(0.85)} }
        @keyframes fadeIn { from{opacity:0;transform:translateY(12px)} to{opacity:1;transform:translateY(0)} }

        /* ── SPLASH ── */
        .splash {
          position: fixed; 
          inset: 0; 
          background: #050508;
          display: flex; 
          align-items: center; 
          justify-content: center;
          z-index: 200; 
          font-family: 'Syne', sans-serif;
        }
        .splash-grid {
          position: relative;
          width: 640px; 
          height: 480px; 
          flex-shrink: 0; 
          pointer-events: none;
          background-image: linear-gradient(rgba(0,255,135,0.035) 1px, transparent 1px),
          linear-gradient(90deg, rgba(0,255,135,0.035) 1px, transparent 1px);
          background-size: 56px 56px;
        }
        .splash-glow {
          position: absolute; 
          width: 500px; height: 500px; 
          border-radius: 50%; 
          pointer-events: none;
          background: radial-gradient(circle, rgba(0,255,135,0.07) 0%, transparent 70%);
        }
        .splash-content {
          position: relative; 
          text-align: center;
          display: flex; 
          flex-direction: column; 
          align-items: center; 
          gap: 24px;
          animation: fadeIn 0.6s ease;
        }
        .splash-eyebrow {
          font-family: 'Space Mono', monospace; 
          font-size: 10px;
          letter-spacing: 4px; 
          color: #00ff87;
        }
        .splash-title {
          font-size: clamp(52px, 7vw, 88px); 
          font-weight: 800;
          letter-spacing: -3px; 
          line-height: 1; color: #fff;
        }
        .splash-title span { 
          color: #00ff87; 
        }

        .splash-sub { 
          font-size: 15px; 
          color: grey; 
          max-width: 400px; 
          line-height: 1.65; 
        }
        .splash-chips { 
          display: flex; 
          gap: 8px; 
          flex-wrap: wrap; 
          justify-content: center; 
        }
        .splash-chip {
          font-family: 'Space Mono', monospace; 
          font-size: 9px; 
          padding: 5px 12px;
          border-radius: 99px;
          border: 1px solid rgba(255,255,255,0.08);
          color: grey; 
          letter-spacing: 0.5px;
        }
        .start-btn {
          padding: 15px 40px; 
          border-radius: 10px; 
          cursor: pointer;
          border: 1px solid rgba(0,255,135,0.4); 
          background: rgba(0,255,135,0.07);
          color: #00ff87; 
          font-family: 'Space Mono', monospace;
          font-size: 12px; 
          font-weight: 700; 
          letter-spacing: 3px;
          transition: all 0.2s ease; margin-top: 4px;
        }
        .start-btn:not(:disabled):hover {
          background: rgba(0,255,135,0.14); 
          border-color: rgba(0,255,135,0.65);
          transform: translateY(-2px); 
          box-shadow: 0 8px 28px rgba(0,255,135,0.1);
        }
        .start-btn:disabled { 
          opacity: 0.35; 
          cursor: not-allowed; 
        }

        .model-status {
          font-family: 'Space Mono', monospace; 
          font-size: 10px; 
          color: grey;
          display: flex; 
          align-items: center; 
          gap: 7px; 
          letter-spacing: 0.5px;
        }
        .model-dot { 
        width: 6px; 
        height: 6px; 
        border-radius: 50%; 
        animation: pulse 1.5s infinite; 
      }

        /* ── TRACKING LAYOUT ── */
        .app {
          min-height: 100vh; 
          width: 100vw;
          display: flex; 
          flex-direction: column;
          background: #050508;
          font-family: 'Syne', sans-serif; 
          color: #e0e0ec;
        }

        /* header */
        .hdr {
          height: 52px; 
          flex-shrink: 0;
          display: flex; 
          align-items: center; 
          justify-content: space-between;
          padding: 0 24px;
          border-bottom: 1px solid rgba(255,255,255,0.05);
          background: #060609;
        }

        .logo { 
          font-size: 18px; 
          font-weight: 800; 
          letter-spacing: -0.5px; 
          color: #fff; 
        }

        .logo span { 
        color: #00ff87; 
        }

        .hdr-right { 
          display: flex; 
          align-items: center; 
          gap: 12px; 
        }

        .state-dot { width: 5px; height: 5px; border-radius: 50%; animation: pulse 2s infinite; }

        .end-btn {
          padding: 6px 16px; 
          border-radius: 7px; 
          cursor: pointer;
          border: 1px solid rgba(248,113,113,0.3);
           background: rgba(248,113,113,0.07);
          color: #f87171; 
          font-family: 'Space Mono', monospace;
          font-size: 9px; 
          font-weight: 700; 
          letter-spacing: 2px; 
          transition: all 0.2s;
        }
        .end-btn:hover { background: rgba(248,113,113,0.16); border-color: rgba(248,113,113,0.55); }

        /* body = single column */
        .body {
          flex: 1; 
          min-height: 0;
          display: flex; 
          flex-direction: column;
          overflow-y: auto;
          align-items: center;
        }

        /* LEFT column (now top section) */
        .left-col {
          display: flex; 
          flex-direction: column;
          min-width: 0; 
          width: 100%;
          align-items: center;
        }

        /* camera — proper aspect ratio, not zoomed in */
        .cam-wrap {
          flex-shrink: 0; 
          width: 100%;
          display: flex; 
          justify-content: center; 
          align-items: center;
          padding: 16px; 
          background: #000;
          border-bottom: 1px solid rgba(255,255,255,0.05);
        }
        .cam-inner {
          position: relative;
          width: 480px; 
          height: 360px;
          flex-shrink: 0; 
          border-radius: 10px; 
          overflow: hidden;
        }
        .cam-inner video {
          position: absolute; 
          top: 0; 
          left: 0;
          width: 100%; 
          height: 100%;
          object-fit: cover; 
          display: block;
        }

        .cam-inner canvas {
          position: absolute; 
          top: 0; 
          left: 0;
          width: 100%; 
          height: 100%;
          pointer-events: none; 
          display: block;
        }
        .cam-badge {
          position: absolute; 
          top: 12px; 
          left: 12px; 
          z-index: 5;
          background: rgba(5,5,8,0.72); 
          backdrop-filter: blur(6px);
          border: 1px solid rgba(255,255,255,0.07); 
          border-radius: 7px;
          padding: 4px 10px; 
          font-family: 'Space Mono', monospace;
          font-size: 8px; 
          color: #555; 
          letter-spacing: 1px;
        }

        .cam-badge b { color: #00ff87; }

        /* score strip */
        .score-strip {
          flex-shrink: 0; 
          width: 100%;
          display: flex; 
          justify-content: center;
          border-top: 1px solid rgba(255,255,255,0.05);
          background: #07070d;
        }
        .score-strip-inner {
          width: 100%; 
          max-width: 560px; 
          height: 76px;
          display: flex; 
          align-items: center; 
          gap: 16px;
          padding: 0 18px; 
          overflow: hidden;
        }
        .ring-wrap { 
          position: relative; 
          width: 60px; 
          height: 60px; 
          flex-shrink: 0; 
        }

        .ring-wrap svg { display: block; }

        .ring-center {
          position: absolute; 
          inset: 0;
          display: flex; 
          flex-direction: column; 
          align-items: center; 
          justify-content: center;
        }

        .ring-num { 
          font-size: 17px; 
          font-weight: 800; 
          line-height: 1; 
        }

        .score-info { 
        flex: 1; 
        display: flex; 
        flex-direction: column;
        gap: 6px; 
        min-width: 0; 
      }

        .state-lbl { 
          font-size: 20px; 
          font-weight: 800; 
          letter-spacing: -0.5px; 
          line-height: 1; 
          transition: color 0.4s; 
        }

        .bar-track {
          height: 3px; 
          background: rgba(255,255,255,0.07); 
          border-radius: 99px; 
          overflow: hidden; 
        }

        .bar-fill { 
          height: 100%; 
          border-radius: 99px; 
          transition: width 0.5s ease, background 0.4s ease; 
        }

        .score-meta { 
          font-family:'Space Mono',monospace; 
          font-size: 8px; 
          color: #3a3a4a; 
          white-space: nowrap; 
          overflow: hidden; 
          text-overflow: ellipsis; 
        }

        /* graph strip */
        .graph-strip {
          flex-shrink: 0; width: 100%;
          display: flex; flex-direction: column; align-items: center;
          padding: 16px 18px 20px;
          border-top: 1px solid rgba(255,255,255,0.05);
          background: #07070d;
        }
        .graph-inner {
          width: 100%; max-width: 560px;
        }
        .strip-lbl { font-family:'Space Mono',monospace; font-size: 8px; color: #2a2a3a; letter-spacing:2px; margin-bottom:6px; }

        /* RIGHT column (now bottom section) */
        .right-col {
          width: 100%;
          display: flex; flex-direction: column; align-items: center;
          background: #060610;
          border-top: 1px solid rgba(255,255,255,0.05);
          padding-bottom: 32px;
        }
        .right-inner {
          width: 100%; max-width: 560px;
          display: flex; flex-direction: column; gap: 0;
          padding-top: 4px;
        }

        .panel {
          padding: 14px 16px;
          border-bottom: 1px solid rgba(255,255,255,0.04);
        }
        .panel-title {
          font-family:'Space Mono',monospace; font-size: 16px; font-weight: bold; color: grey;
          letter-spacing: 2px; text-transform: uppercase; margin-bottom: 10px;
        }

        /* metrics */
        .metrics-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 6px; }
        .metric {
          background: rgba(255,255,255,0.018); border: 1px solid rgba(255,255,255,0.04);
          border-radius: 7px; padding: 8px 10px;
        }
        .metric-lbl { font-family:'Space Mono',monospace; font-size: 10px; color: lime; letter-spacing:1.5px; margin-bottom:2px; }
        .metric-val { font-size: 13px; font-weight: 700; color: #bbb; }

      

        /* bottom end session button */
        .bottom-end-wrap {
          display: flex; justify-content: center;
          width: 560px; max-width: 100%;
          padding: 24px 0 36px;
        }
        .bottom-end-btn {
          width: 50%; padding: 13px 0; border-radius: 9px; cursor: pointer;
          border: 1px solid rgba(248,113,113,0.4); background: rgba(248,113,113,0.08);
          color: #f87171; font-family: 'Space Mono', monospace;
          font-size: 10px; font-weight: 700; letter-spacing: 2px; transition: all 0.2s;
        }
        .bottom-end-btn:hover { background: rgba(248,113,113,0.18); border-color: rgba(248,113,113,0.65); }

        /* study */
        .study-text { font-size: 12px; line-height: 1.7; transition: all 0.3s; }
        

        /* ── SUMMARY ── */
        .summary-screen {
          position: fixed; inset: 0; background: #050508; z-index: 200;
          display: flex; align-items: center; justify-content: center;
          padding: 40px; font-family: 'Syne', sans-serif;
          animation: fadeIn 0.4s ease;
        }
        .summary-inner { width: 100%; max-width: 680px; }

        .summary-title { font-size: 44px; font-weight: 800; letter-spacing: -2px; margin-bottom: 4px; }

        .summary-title span { color: #00ff87; }
        
        .summary-date { font-family:'Space Mono',monospace; font-size: 10px; color: #333; margin-bottom: 28px; }
        
        .summary-grid { display: grid; grid-template-columns: repeat(3,1fr); gap: 10px; margin-bottom: 18px; }
        
        .summary-stat {
          background: #0c0c14; border: 1px solid rgba(255,255,255,0.05);
          border-radius: 12px; padding: 18px;
        }
        .summary-stat-lbl { font-family:'Space Mono',monospace; font-size: 8px; color: #2a2a3a; letter-spacing:1.5px; margin-bottom:6px; }

        .summary-stat-val { font-size: 28px; font-weight: 800; color: #00ff87; }

        .summary-actions { display: flex; gap: 10px; }

        .export-btn {
          flex: 1; padding: 13px; border-radius: 9px; border: none;
          background: #00ff87; color: #050508;
          font-family:'Space Mono',monospace; font-size: 10px; font-weight: 700;
          letter-spacing: 2px; cursor: pointer; transition: opacity 0.2s;
        }

        .export-btn:hover { opacity: 0.85; }

        .new-session-btn {
          flex: 1; 
          padding: 13px; 
          border-radius: 9px;
          border: 1px solid rgba(255,255,255,0.08); 
          background: transparent; 
          color: #666;
          font-family:'Space Mono',monospace; 
          font-size: 10px; 
          font-weight: 700;
          letter-spacing: 2px; 
          cursor: pointer; 
          transition: all 0.2s;
        }
        .new-session-btn:hover { border-color: rgba(255,255,255,0.2); color: #aaa; }
      `}</style>

      {/* SPLASH */}
      {screen === "splash" && (
        <div className="splash">
          <div className="splash-grid" />
          <div className="splash-glow" />
          <div className="splash-content">
            <div className="splash-eyebrow">AI FOCUS MONITOR</div>
            <div className="splash-title">Flow<span>State</span></div>
            <div className="splash-sub">
              Real-time attention tracking using computer vision and machine learning.
            </div>
            <div className="splash-chips">
              {["MediaPipe","EAR Analysis","Blink Detection","Head Pose","ML Classifier"].map((f) => (
                <span className="splash-chip" key={f}>{f}</span>
              ))}
            </div>
            <button className="start-btn" onClick={startSession} disabled={!modelReady}>
              {modelReady ? "▶  START SESSION" : "LOADING MODEL…"}
            </button>
            <div className="model-status">
              <div className="model-dot" style={{ background: modelReady ? "#00ff87" : "#fbbf24" }} />
              {modelReady ? "MODEL READY" : "LOADING MEDIAPIPE…"}
            </div>
          </div>
        </div>
      )}

      {/* SUMMARY */}
      {screen === "summary" && sessionSummary && (
        <div className="summary-screen">
          <div className="summary-inner">
            <div className="summary-title">Session <span>Complete</span></div>
            <div className="summary-date">{sessionSummary.date}</div>
            <div className="summary-grid">
              {[
                { l: "DURATION",            v: sessionSummary.duration },
                { l: "AVG FOCUS",           v: `${sessionSummary.avgFocus}%` },
                { l: "PEAK FOCUS",          v: `${sessionSummary.maxFocus}%` },
                { l: "MIN FOCUS",           v: `${sessionSummary.minFocus}%` },
                { l: "TOTAL BLINKS",        v: sessionSummary.totalBlinks },
                { l: "DISTRACTION WINDOWS", v: sessionSummary.distractionWindows },
              ].map(({ l, v }) => (
                <div className="summary-stat" key={l}>
                  <div className="summary-stat-lbl">{l}</div>
                  <div className="summary-stat-val">{v}</div>
                </div>
              ))}
            </div>
            <div className="summary-actions">
              <button className="export-btn" onClick={exportCSV}>EXPORT CSV</button>
              <button className="new-session-btn" onClick={() => { setSessionSummary(null); setScreen("splash"); }}>
                NEW SESSION
              </button>
            </div>
          </div>
        </div>
      )}

      {/* TRACKING */}
      {screen === "tracking" && (
        <div className="app">
          <header className="hdr">
            <div className="logo">Flow<span>State</span></div>
            <div className="hdr-right">
            </div>
          </header>

          <div className="body">
            {/* LEFT */}
            <div className="left-col">
              <div className="cam-wrap">
                <div className="cam-inner">
                  <Webcam
                    ref={webcamRef}
                    audio={false}
                    mirrored
                    videoConstraints={{ width: 640, height: 480, facingMode: "user" }}
                    style={{ position: "absolute", top: 0, left: 0, width: "100%", height: "100%", objectFit: "cover" }}
                  />
                  <canvas
                    ref={canvasRef}
                    style={{ position: "absolute", top: 0, left: 0, pointerEvents: "none" }}
                  />
                  <div className="cam-badge"><b>LIVE</b></div>
                </div>
              </div>

              <div className="score-strip">
                <div className="score-strip-inner">
                <div className="ring-wrap">
                  <svg width="60" height="60" viewBox="0 0 60 60">
                    <circle cx="30" cy="30" r="24" fill="none" stroke="rgba(255,255,255,0.05)" strokeWidth="5"/>
                    <circle cx="30" cy="30" r="24" fill="none" stroke={stateColor} strokeWidth="5"
                      strokeLinecap="round"
                      strokeDasharray={`${2 * Math.PI * 24}`}
                      strokeDashoffset={`${2 * Math.PI * 24 * (1 - focusScore / 100)}`}
                      transform="rotate(-90 30 30)"
                      style={{ transition: "stroke-dashoffset 0.5s ease, stroke 0.4s ease" }}
                    />
                  </svg>
                  <div className="ring-center">
                    <div className="ring-num" style={{ color: stateColor }}>{focusScore}</div>
                  </div>
                </div>
                <div className="score-info">
                  <div className="state-lbl" style={{ color: stateColor }}>{focusState}</div>
                  <div className="bar-track">
                    <div className="bar-fill" style={{ width: `${focusScore}%`, background: stateColor }} />
                  </div>
                  <div className="score-meta">
                    HEAD: {headPose} · EYES: {eyeState} · BLINKS: {blinkCount} · {sessionDuration}
                  </div>
                </div>
                </div>
              </div>

              <div className="graph-strip">
                <div className="graph-inner">
                  <div className="strip-lbl">FOCUS TREND</div>
                  <FocusGraph data={focusHistory} />
                </div>
              </div>
            </div>

            {/* RIGHT */}
            <div className="right-col">
              <div className="right-inner">
              <div className="panel">
                <div className="panel-title">Live Metrics</div>
                <div className="metrics-grid">
                  {metrics.map(({ label, value }) => (
                    <div className="metric" key={label}>
                      <div className="metric-lbl">{label}</div>
                      <div className="metric-val">{value}</div>
                    </div>
                  ))}
                </div>
              </div>

              <div className="panel" style={{
                borderColor: focusState === "Distracted" ? "rgba(248,113,113,0.15)" : "rgba(255,255,255,0.04)"
              }}>
                <div className="panel-title">Study Content</div>
                <div className="study-text" style={{
                  color: focusState === "Distracted" ? "#f87171" : "#666",
                  fontSize: focusState === "Distracted" ? "15px" : "12px",
                }}>
                  Binary Search works by repeatedly dividing the search space in half until the target element is found.
                </div>
                
              </div>
              </div>
            </div>

            <div className="bottom-end-wrap">
              <button className="bottom-end-btn" onClick={endSession}>■ END SESSION</button>
            </div>
          </div>
        </div>
      )}
    </>
  );
}

export default FaceTracker;