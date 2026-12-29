# RecruitVision: AI-Powered Interview Analyzer

RecruitVision analyzes a recorded job interview and returns a structured report on eye contact, confidence signals, emotions and speaking fluency. It combines computer vision, speech recognition and text analysis in a single pipeline.

Developed as a Computer Engineering graduation project by a team of two.

> The interface and the generated feedback are in Turkish.

## How it works

```mermaid
flowchart LR
    A[Streamlit UI] -->|video| B[FastAPI]
    B --> C[MediaPipe<br/>face, gaze, head pose]
    C --> D[Whisper<br/>transcript]
    D --> E[DeepFace<br/>emotions]
    E --> F[Text analysis<br/>fluency]
    F --> G[JSON report]
    G --> A
    A --> H[Gemini commentary]
    A --> I[PDF report]
```

1. The user uploads a video in the Streamlit app.
2. The API returns a job ID immediately and runs the analysis in the background.
3. The app polls the job until the report is ready, then shows scores, a radar chart and written feedback.
4. Gemini can add an HR-style commentary, and the result can be downloaded as a PDF.

## Technical highlights

- **Gaze and head pose:** MediaPipe Face Mesh landmarks with OpenCV `solvePnP` to estimate where the candidate is looking
- **Blink and mouth tracking:** computed from eye and mouth aspect ratios
- **Speech-aware emotion analysis:** frames where the mouth is open are skipped, because talking distorts DeepFace predictions
- **Transcription:** OpenAI Whisper, configured for Turkish with the medium model
- **Fluency analysis:** Turkish and English filler words, repetitions, vocabulary richness and speaking rate, written without external NLP libraries
- **Asynchronous API:** upload, status, result and cleanup endpoints

## Tech stack

| Layer | Technologies |
|---|---|
| Backend | Python 3.11, FastAPI, MediaPipe, OpenCV, DeepFace, TensorFlow, OpenAI Whisper, MoviePy |
| Frontend | Streamlit, Plotly, Google Gemini, FPDF, Matplotlib |

## Scoring

| Metric | Weight | Source |
|---|---|---|
| Eye contact | 30% | MediaPipe |
| Confidence signals | 30% | MediaPipe (gaze, head stability, mouth movement, face presence) |
| Positivity | 25% | DeepFace |
| Face presence | 15% | MediaPipe |

Grades: A (85+), B (70+), C (55+), D (40+), F (below 40).

## API

| Method | Endpoint | Description |
|---|---|---|
| POST | `/analyze` | Upload a video and start the analysis |
| GET | `/report/{job_id}` | Get the job status or the finished report |
| DELETE | `/report/{job_id}` | Delete the job and its files |
| GET | `/health` | Check that the server is running |

## Getting started

**Requirements:** Windows, Python 3.11, FFmpeg and a Gemini API key.

**Backend**

```bash
cd backend
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt
```

**Frontend** (in a second terminal)

```bash
cd frontend
pip install -r requirements.txt
```

Create a `.env` file inside `frontend`:

```
GEMINI_API_KEY=your_api_key_here
```

**Run:** double-click `projeyi_baslat.bat`. It starts both the backend and the frontend. To start them manually:

```bash
# Terminal 1, in Command Prompt
cd backend
.\venv\Scripts\activate
set WHISPER_MODEL=medium
set WHISPER_LANGUAGE=tr
uvicorn api:app

# Terminal 2
cd frontend
python -m streamlit run app.py
```

The app opens at `http://localhost:8501`.

## Limitations

- Scores are heuristic and have not been validated against human evaluators. This is an academic prototype and should not be used to make real hiring decisions.
- Jobs are kept in memory, so they are lost when the server restarts.

## Team

| Developer | Role |
|---|---|
| [Emin Badur](https://github.com/eminbadur) | Backend: computer vision, audio processing, text analysis, FastAPI |
| [Neda Filiz Saygılı](https://github.com/nedasaygili) | Frontend: Streamlit interface, Gemini integration, PDF report |
