# PathPilot – AI Career Assistant

An AI-powered resume analysis and placement assistant that helps job seekers evaluate their resumes against job descriptions, identify skill gaps, assess career readiness, and prepare for interviews.

## Overview

PathPilot combines Machine Learning, semantic analysis, and Generative AI to provide personalized career guidance.

Users can upload a resume in PDF format and enter a target job description to receive insights into their skills, practical experience, areas for improvement, and interview preparation.

## Key Features

- **Resume Analysis:** Upload and extract information from PDF resumes.
- **Resume Classification:** Automatically classify resumes using a trained Machine Learning model.
- **Skill Matching:** Identify required skills and classify them based on resume evidence.
- **Practical Skill Assessment:** Distinguish between skills supported by practical experience and skills that are only mentioned.
- **Skill Gap Analysis:** Identify missing or insufficiently demonstrated skills.
- **Semantic Analysis:** Evaluate textual and semantic similarity between resumes and job descriptions.
- **Career Readiness:** Provide a preliminary assessment of job readiness.
- **Personalized Recommendations:** Generate AI-powered suggestions for improving resumes and addressing skill gaps.
- **Interview Preparation:** Generate role-related technical and practical interview questions.
- **AI Answer Evaluation:** Evaluate typed and spoken interview answers and provide feedback and improvement suggestions.

## Technology Stack

| Component           | Technologies                |
| ------------------- | --------------------------- |
| Frontend            | React 19, Vite              |
| Backend             | Python, FastAPI             |
| Machine Learning    | Scikit-learn, NumPy, Joblib |
| Semantic Processing | Sentence Transformers       |
| Skill Extraction    | GLiNER                      |
| Generative AI       | Google Gemini API           |
| PDF Processing      | PyMuPDF                     |
| OCR                 | Tesseract, Pytesseract      |

## Machine Learning and AI Approach

PathPilot uses trained Machine Learning models and AI-based semantic processing.

### 1. Resume Classification

A trained resume classification model identifies the professional category of an uploaded resume.

The project uses a trained Scikit-learn model saved in Joblib format.

### 2. Skill Matching

A trained skill-matching model evaluates the relationship between skills required by a job description and evidence found in the resume.

The analysis considers whether a skill is demonstrated through practical experience or merely mentioned.

### 3. Semantic Analysis

Sentence Transformers are used to generate semantic representations of text and support meaning-based comparisons between resume content and job requirements.

GLiNER is used for skill and entity extraction.

### 4. Generative AI

Google Gemini API supports personalized recommendations, interview question generation, and evaluation of candidate answers.

## Project Structure

```text
PathPilot/
│
├── backend/
│   ├── main.py
│   ├── skill_extractor.py
│   ├── models/
│   │   └── pathpilot_skill_match_model_candidate.joblib
│   ├── pathpilot_resume_classifier.joblib
│   ├── requirements.txt
│   └── training scripts
│
├── frontend/
│   ├── public/
│   ├── src/
│   ├── package.json
│   ├── package-lock.json
│   └── vite.config.js
│
├── .gitignore
└── README.md
```

## Installation and Setup

### Prerequisites

- Python 3.12
- Node.js and npm
- Git
- Tesseract OCR
- Google Gemini API key

### 1. Clone the Repository

```bash
git clone https://github.com/afnanfatima-lab/PathPilot.git
cd PathPilot
```



### 2. Backend Setup

Navigate to the backend directory:

```bash
cd backend
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

### 3. Configure Environment Variables

Create a `.env` file inside the backend directory:

```env
GEMINI_API_KEY=your_gemini_api_key
```

Use your own Gemini API key. Never commit this file to GitHub.

### 4. Configure Tesseract OCR

Install Tesseract OCR separately and ensure its executable is accessible to Pytesseract.

### 5. Run the Backend

From the backend directory:

```bash
uvicorn main:app --reload
```

The FastAPI backend will run at:

[http://127.0.0.1:8000](http://127.0.0.1:8000)

### 6. Frontend Setup

Open another terminal and navigate to the frontend directory:

```bash
cd frontend
```

Install dependencies:

```bash
npm install
```

Start the development server:

```bash
npm run dev
```

Open the local URL displayed by Vite in your browser.

## Machine Learning Models

The repository includes the trained model files used by the application:

- Resume classification model
- Skill-matching model

The original training datasets are not included in this repository. Large training files and generated intermediate datasets are excluded to keep the repository lightweight.

Pretrained semantic models may be downloaded automatically when required.

## Future Enhancements

- Expand the training datasets and model evaluation.
- Improve personalized job recommendations.
- Add more career development and placement preparation features.
- Enhance model performance and assessment capabilities.

## Screenshots

### Resume Analysis
![Resume Analysis](screenshots/resume-analysis.png)

### Skill Gap Analysis
![Skill Gap Analysis](screenshots/skill-gap-analysis.png)

### AI Recommendations
![AI Recommendations](screenshots/recommendations.png)

### Interview Preparation
![Interview Preparation](screenshots/interview-preparation.png)

### Answer Evaluaton
![Answer Evaluation](screenshots/ianswer-evaluation.png)

## Project Information

**Project Name:** PathPilot – AI Career Assistant

**Domain:** Artificial Intelligence, Machine Learning and Web Development

**Purpose:** Personalized career readiness and job matching assistance.
