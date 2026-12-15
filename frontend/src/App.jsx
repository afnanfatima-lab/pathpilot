import { useEffect, useRef, useState } from "react";
import "./App.css";

const API_URL = "http://127.0.0.1:8000";

function ScoreCard({ title, value, description, icon, color, isCount = false }) {
  const numericValue = Number(value);
  const validValue = Number.isFinite(numericValue) ? numericValue : 0;
  const progress = Math.min(100, Math.max(0, validValue));

  return (
    <article className={`score-card score-${color}`}>
      <div className="score-card-top">
        <span className="score-icon">{icon}</span>
        <span className="score-card-label">{title}</span>
      </div>

      <strong>
        {isCount ? validValue : `${validValue}%`}
      </strong>

      {!isCount && (
        <div
          className="score-progress"
          role="progressbar"
          aria-label={title}
          aria-valuenow={progress}
          aria-valuemin="0"
          aria-valuemax="100"
        >
          <span style={{ width: `${progress}%` }} />
        </div>
      )}

      <p>{description}</p>
    </article>
  );
}

function App() {
  const [file, setFile] = useState(null);
  const [jobDescription, setJobDescription] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState(null);
  const [currentView, setCurrentView] = useState("analysis");
  const [interviewQuestions, setInterviewQuestions] = useState(null);
  const [interviewLoading, setInterviewLoading] = useState(false);
  const [interviewError, setInterviewError] = useState("");
  const [interviewAnswers, setInterviewAnswers] = useState({});
  const [evaluations, setEvaluations] = useState({});
  const [overallInterviewScore, setOverallInterviewScore] = useState(null);
  const [evaluationLoading, setEvaluationLoading] = useState({});
  const [evaluationErrors, setEvaluationErrors] = useState({});

  const [listeningKey, setListeningKey] = useState(null);
  const [voiceErrors, setVoiceErrors] = useState({});

  const recognitionRef = useRef(null);
  const recognitionSessionRef = useRef(0);

  async function handleSubmit(event) {
    event.preventDefault();

    if (!file) {
      setError("Please upload your resume in PDF format.");
      return;
    }

    if (!jobDescription.trim()) {
      setError("Please enter a job description.");
      return;
    }

    const formData = new FormData();
    formData.append("file", file);
    formData.append("job_description", jobDescription);

    setLoading(true);
    setError("");
    setResult(null);

    try {
      const response = await fetch(`${API_URL}/analyze-resume`, {
        method: "POST",
        body: formData,
      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.detail || "Resume analysis failed.");
      }

      setResult(data);
    } catch (err) {
      setError(
        err.message ||
          "Could not connect to the backend. Make sure Python is running."
      );
    } finally {
      setLoading(false);
    }
  }
  
  const handleInterviewPreparation = async () => {
    if (!file || !jobDescription.trim()) {
      setInterviewError("Resume or job description is missing. Please return to the analysis page.");
      return;
    }

    setInterviewLoading(true);
    setInterviewError("");
    setInterviewQuestions(null);

    try {
      const formData = new FormData();
      formData.append("resume_text", result.extracted_text);
      formData.append("job_description", jobDescription);

      const response = await fetch(
        `${API_URL}/generate-interview-questions`,
        {
          method: "POST",
          body: formData,
        }
      );

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.detail || "Failed to generate interview questions.");
      }

      setInterviewQuestions(data.questions);
    } catch (err) {
      setInterviewError(err.message || "Something went wrong.");
    } finally {
      setInterviewLoading(false);
    }
  };
    const stopVoiceInput = () => {
    // Invalidate callbacks from the previous recognition session.
    recognitionSessionRef.current += 1;

    if (recognitionRef.current) {
      recognitionRef.current.onend = null;
      recognitionRef.current.onerror = null;
      recognitionRef.current.onresult = null;

      recognitionRef.current.stop();
      recognitionRef.current = null;
    }

    setListeningKey(null);
  };

  const handleVoiceInput = (answerKey) => {
    const SpeechRecognition =
      window.SpeechRecognition || window.webkitSpeechRecognition;

    if (!SpeechRecognition) {
      setVoiceErrors((previous) => ({
        ...previous,
        [answerKey]: "Voice input is not supported in this browser. Please use Chrome or Edge."
      }));
      return;
    }

    // Stop any previous microphone session safely.
    stopVoiceInput();

    setVoiceErrors((previous) => ({
      ...previous,
      [answerKey]: ""
    }));

    const recognition = new SpeechRecognition();
    const sessionId = recognitionSessionRef.current;

    recognition.lang = "en-IN";
    recognition.continuous = false;
    recognition.interimResults = false;
    recognition.maxAlternatives = 1;

    recognitionRef.current = recognition;

    recognition.onstart = () => {
      if (recognitionSessionRef.current === sessionId) {
        setListeningKey(answerKey);
      }
    };

    recognition.onresult = (event) => {
      if (recognitionSessionRef.current !== sessionId) return;

      const transcript = event.results[0][0].transcript.trim();

      if (transcript) {
        setInterviewAnswers((previous) => {
          const existingAnswer = previous[answerKey] || "";

          return {
            ...previous,
            [answerKey]: existingAnswer
              ? `${existingAnswer.trim()} ${transcript}`
              : transcript
          };
        });

        // Clear an earlier evaluation because the answer changed.
        setEvaluations((previous) => ({
          ...previous,
          [answerKey]: null
        }));
      }
    };

    recognition.onerror = (event) => {
      if (recognitionSessionRef.current !== sessionId) return;

      let message = "Voice input failed. Please try again.";

      if (event.error === "not-allowed") {
        message = "Microphone permission was denied. Please allow microphone access in your browser.";
      } else if (event.error === "no-speech") {
        message = "No speech was detected. Please try speaking again.";
      } else if (event.error === "audio-capture") {
        message = "No microphone was detected. Check your microphone connection.";
      }

      setVoiceErrors((previous) => ({
        ...previous,
        [answerKey]: message
      }));
    };

    recognition.onend = () => {
      if (recognitionSessionRef.current === sessionId) {
        recognitionRef.current = null;
        setListeningKey(null);
      }
    };

    try {
      recognition.start();
    } catch (err) {
      recognitionRef.current = null;
      setListeningKey(null);

      setVoiceErrors((previous) => ({
        ...previous,
        [answerKey]: "Could not start microphone. Please try again."
      }));
    }
  };

  const handleEvaluateAllAnswers = async () => {
    const answers = Object.entries(interviewQuestions || {}).flatMap(
      ([category, questions]) =>
        questions.map((item, index) => {
          const questionId = `${category}-${index}`;

          return {
            question_id: questionId,
            question: item.question,
            answer: interviewAnswers[questionId] || "",
            category: item.category || category,
            difficulty: item.difficulty || "Medium"
          };
        })
    ).filter((item) => item.answer.trim());

    if (!answers.length) {
      setEvaluationErrors({
        __batch__: "Please answer at least one interview question first."
      });
      return;
    }

    setEvaluationLoading({ __batch__: true });
    setEvaluationErrors({});
    setOverallInterviewScore(null);

    try {
      const formData = new FormData();

      formData.append("answers_json", JSON.stringify(answers));
      formData.append("resume_text", result?.extracted_text || "");
      formData.append("job_description", jobDescription);

      const response = await fetch(
        `${API_URL}/evaluate-interview-answer`,
        {
          method: "POST",
          body: formData
        }
      );

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.detail || "Interview evaluation failed.");
      }

      const evaluation = data.evaluation;

      const evaluationMap = {};

      evaluation.evaluations.forEach((item) => {
        evaluationMap[item.question_id] = item;
      });

      setEvaluations((previous) => ({
        ...previous,
        ...evaluationMap
      }));

      setOverallInterviewScore(evaluation.overall_interview_score);

    } catch (err) {
      setEvaluationErrors({
        __batch__: err.message || "Could not evaluate your answers."
      });
    } finally {
      setEvaluationLoading({});
    }
  };

  useEffect(() => {
    return () => {
      recognitionSessionRef.current += 1;

      if (recognitionRef.current) {
        recognitionRef.current.onend = null;
        recognitionRef.current.onerror = null;
        recognitionRef.current.onresult = null;
        recognitionRef.current.stop();
        recognitionRef.current = null;
      }
    };
  }, []);


  const resumeSkills = result?.resume_skills || [];
  const matchedSkills = result?.matched_skills || [];
  const missingSkills = result?.missing_skills || [];
  const jobSkills = result?.job_skills || [];
  const priorities = result?.prioritized_skills || [];
  const sections = result?.section_checks || [];
  const technicalSkills = result?.technical_skill_matches || [];
  const softSkills = result?.soft_skill_matches || [];
  const recommendations = result?.recommendations || [];

  if (currentView === "interview") {
  return (
    <div className="app">
      <header className="topbar">
        <a className="brand" href="/">
          <span className="brand-icon">P</span>
          <span>PathPilot</span>
        </a>

        <div className="header-right">
          <span className="header-dot" />
          <span className="topbar-label">Interview Preparation</span>
        </div>
      </header>

      <main className="main-content">
        <section className="hero">
          <span className="eyebrow">YOUR NEXT CAREER STEP</span>

          <h1>
            Prepare with confidence.
            <br />
            <span>Perform your best.</span>
          </h1>

          <p>
            Practice personalized interview questions based on
            your uploaded resume and selected job description.
          </p>
        </section>

        <section className="workspace">
          <div className="section-heading">
            <div>
              <span className="eyebrow">INTERVIEW PREPARATION</span>
              <h2>Your interview practice space</h2>
              <p className="section-subtitle">
                Your previously submitted resume and job description
                will be used to generate relevant questions.
              </p>
            </div>
          </div>

          
          <div className="interview-content">

            <div className="interview-intro">
              <h2>Your Personalized Interview Questions</h2>
              <p>
                Questions generated using your uploaded resume
                and target job description.
              </p>
            </div>

            {!interviewQuestions && !interviewLoading && (
              <button
                className="analyze-button"
                type="button"
                onClick={handleInterviewPreparation}
              >
                Generate Interview Questions
                <span>→</span>
              </button>
            )}

            
            {interviewQuestions && (
              <div>
                <div className="batch-evaluation">
                  <button
                    type="button"
                    className="analyze-button"
                    disabled={!!evaluationLoading.__batch__}
                    onClick={handleEvaluateAllAnswers}
                  >
                    {evaluationLoading.__batch__
                      ? "Evaluating all answers..."
                      : "Evaluate All Answers →"}
                  </button>

                  {evaluationErrors.__batch__ && (
                    <p className="error-message" role="alert">
                      {evaluationErrors.__batch__}
                    </p>
                  )}

                  {overallInterviewScore !== null && (
                    <div className="evaluation-overall">
                      <strong>{overallInterviewScore}/10</strong>
                      <span>Overall Interview Score</span>
                    </div>
                  )}
                </div>
                {Object.entries(interviewQuestions).map(([category, questions]) => (
                  <section className="question-category" key={category}>
                    <h3>{category.replaceAll("_", " ")}</h3>

                    {questions.map((item, index) => {
                      const answerKey = `${category}-${index}`;

                      return (
                        <div className="question-card" key={answerKey}>
                          <span className="question-number">
                            Question {index + 1}
                          </span>

                          <h4>{item.question}</h4>

                          <p>{item.category} · {item.difficulty}</p>

                          <label className="field-label">
                            Your Answer
                          </label>

                          <textarea
                            rows={5}
                            placeholder="Type your answer or use the microphone..."
                            value={interviewAnswers[answerKey] || ""}
                            onChange={(event) => {
                              setInterviewAnswers((previous) => ({
                                ...previous,
                                [answerKey]: event.target.value
                              }));

                              setEvaluations((previous) => ({
                                ...previous,
                                [answerKey]: null
                              }));
                            }}
                          />

                          <div className="interview-answer-actions">
                            <button
                              type="button"
                              className="voice-button"
                              onClick={() => {
                                if (listeningKey === answerKey) {
                                  stopVoiceInput();
                                } else {
                                  handleVoiceInput(answerKey);
                                }
                              }}
                            >
                              {listeningKey === answerKey ? "■ Stop Recording" : "🎙 Speak Answer"}
                            </button>

                          
                          </div>

                          {voiceErrors[answerKey] && (
                            <p className="error-message" role="alert">
                              {voiceErrors[answerKey]}
                            </p>
                          )}

                          {evaluationErrors[answerKey] && (
                            <p className="error-message" role="alert">
                              {evaluationErrors[answerKey]}
                            </p>
                          )}

                          {evaluations[answerKey] && (
                            <div className="answer-evaluation">
                              <h4>AI Answer Evaluation</h4>

                              <div className="evaluation-overall">
                                <strong>
                                  {evaluations[answerKey].overall_score}/10
                                </strong>
                                <span>Overall Score</span>
                              </div>

                              <h5>Performance Breakdown</h5>

                              <div className="evaluation-scores">
                                {Object.entries(evaluations[answerKey].scores || {}).map(
                                  ([criterion, score]) => (
                                    <div key={criterion} className="evaluation-score-item">
                                      <span>
                                        {criterion.replaceAll("_", " ")}
                                      </span>
                                      <strong>{score}/10</strong>
                                    </div>
                                  )
                                )}
                              </div>

                              <h5>Strengths</h5>
                              <ul>
                                {(evaluations[answerKey].strengths || []).map((point, index) => (
                                  <li key={index}>{point}</li>
                                ))}
                              </ul>

                              <h5>Areas to Improve</h5>
                              <ul>
                                {(evaluations[answerKey].improvements || []).map((point, index) => (
                                  <li key={index}>{point}</li>
                                ))}
                              </ul>

                              <h5>Missing Points</h5>
                              <ul>
                                {(evaluations[answerKey].missing_points || []).map((point, index) => (
                                  <li key={index}>{point}</li>
                                ))}
                              </ul>

                              <h5>AI Feedback</h5>
                              <p>{evaluations[answerKey].feedback}</p>
                            </div>
                          )}
                        </div>
                      );
                    })}
                  </section>
                ))}
              </div>
            )}

          </div>


          <button
            className="analyze-button"
            type="button"
            onClick={() => setCurrentView("analysis")}
          >
            ← Back to Resume Analysis
          </button>
        </section>
      </main>
    </div>
  );
}

  return (
    <div className="app">
      <header className="topbar">
        <a className="brand" href="/">
          <span className="brand-icon">P</span>
          <span>PathPilot</span>
        </a>

        <div className="header-right">
          <span className="header-dot" />
          <span className="topbar-label">AI Career Assistant</span>
        </div>
      </header>

      <main className="main-content">
        {/* HERO SECTION */}
        <section className="hero">
          <span className="eyebrow">
            YOUR CAREER, YOUR NEXT STEP
          </span>

          <h1>
            Make your resume work
            <br />
            <span>for your future.</span>
          </h1>

          <p>
            Analyze your resume, compare it with a target job, discover
            missing skills, and get actionable recommendations to
            strengthen your career opportunities.
          </p>

          <div className="hero-features">
            <span>✦ Resume Analysis</span>
            <span>✦ Skill Gap Detection</span>
            <span>✦ Career Recommendations</span>
          </div>
        </section>

        {/* RESUME UPLOAD SECTION */}
        <section className="workspace">
          <div className="section-heading">
            <div>
              <span className="eyebrow">RESUME ANALYZER</span>
              <h2>Start your career assessment</h2>
              <p className="section-subtitle">
                Upload your resume and enter the job description you
                want to target.
              </p>
            </div>

            <span className="step-label">STEP 01 · ANALYZE</span>
          </div>

          <form className="analysis-form" onSubmit={handleSubmit}>
            <label className="field-label" htmlFor="resume">
              <span className="field-number">01</span>
              Upload your resume
            </label>

            <label className="upload-box" htmlFor="resume">
              <span className="upload-icon">↑</span>

              <strong>
                {file ? file.name : "Choose your resume PDF"}
              </strong>

              <span>
                {file
                  ? "Your resume is ready for analysis"
                  : "Click to browse and select your resume"}
              </span>

              <span className="upload-format">
                PDF FORMAT · MAXIMUM SIZE 5 MB
              </span>

              <input
                id="resume"
                type="file"
                accept=".pdf,application/pdf"
                onChange={(event) => {
                  setFile(event.target.files?.[0] || null);
                  setError("");
                  setResult(null);
                }}
              />
            </label>

            <label className="field-label" htmlFor="job-description">
              <span className="field-number">02</span>
              Target job description
            </label>

            <textarea
              id="job-description"
              value={jobDescription}
              onChange={(event) => setJobDescription(event.target.value)}
              placeholder="Paste the job description here. For example: We are looking for a Python developer with knowledge of SQL, FastAPI, REST APIs and problem-solving..."
              rows={7}
            />

            <div className="form-helper">
              <span>ⓘ</span>
              Include the job requirements and skills for a more
              relevant comparison.
            </div>

            <button
              className="analyze-button"
              type="submit"
              disabled={loading}
            >
              {loading ? (
                <>
                  <span className="loading-spinner" />
                  Analyzing your resume...
                </>
              ) : (
                <>
                  Analyze my resume
                  <span>→</span>
                </>
              )}
            </button>
          </form>

          {error && (
            <div className="error-message" role="alert">
              <span>!</span>
              {error}
            </div>
          )}
        </section>

        {/* ANALYSIS RESULTS */}
        {result && (
          <section className="results" aria-live="polite">
            <div className="results-heading">
              <div>
                <span className="eyebrow">YOUR CAREER INSIGHTS</span>
                <h2>Resume analysis dashboard</h2>
                <p className="result-filename">
                  Analyzed file: {result.filename}
                </p>
              </div>

              <span className="success-label">
                <span>✓</span> Analysis complete
              </span>
            </div>
            {/* ML RESUME CATEGORY PREDICTION */}
            <div className="result-card">
              <div className="result-title-row">
                <div>
                  <span className="result-kicker">MACHINE LEARNING</span>
                  <h3>Predicted Resume Category</h3>
                </div>
                <span className="recommendation-icon">✦</span>
              </div>

              <div className="tag-list">
                <span className="tag tag-match">
                  {result.predicted_category || "Category unavailable"}
                </span>
              </div>

              <p className="priority-description">
                Predicted using PathPilot's trained machine learning classifier.
              </p>
            </div>

            {/* SCORE DASHBOARD */}
            <div className="dashboard-intro">
              <div>
                <h3>Your performance overview</h3>
                <p>
                  A snapshot of how your resume compares with the
                  selected job requirements.
                </p>
              </div>
              <span className="dashboard-icon">✦</span>
            </div>

            <div className="score-grid">
              <ScoreCard
                title="Text Similarity"
                value={result.job_match_score}
                description="Text overlap with the job description"
                icon="Aa"
                color="blue"
              />

              <ScoreCard
                title="Semantic Similarity"
                value={result.semantic_similarity_score}
                description="Meaning-based similarity"
                icon="✧"
                color="purple"
              />

              <ScoreCard
                title="Skill Match"
                value={result.skill_match_score}
                description={
                  jobSkills.length > 0
                    ? `${matchedSkills.length} of ${jobSkills.length} detected job skills matched`
                    : "No supported skills detected in the job description"
                }
                icon="✓"
                color="green"
              />

              <ScoreCard
                title="Readiness Estimate"
                value={result.readiness_score}
                description="Preliminary rule-based assessment"
                icon="↗"
                color="orange"
              />

              <ScoreCard
                title="Skills Identified"
                value={resumeSkills.length}
                description="Skills found in your resume text"
                icon="⌘"
                color="blue"
                isCount
              />
            </div>

            {/* RESUME SKILLS */}
            <div className="result-card">
              <div className="result-title-row">
                <div>
                  <span className="result-kicker">RESUME PROFILE</span>
                  <h3>Skills found in your resume</h3>
                </div>
                <span className="result-count">
                  {resumeSkills.length} skills
                </span>
              </div>

              <div className="tag-list">
                {resumeSkills.length ? (
                  resumeSkills.map((skill) => (
                    <span className="tag" key={skill}>
                      {skill}
                    </span>
                  ))
                ) : (
                  <p>
                    No supported skills were detected in the extracted text.
                  </p>
                )}
              </div>
            </div>

            {/* MATCHED SKILLS */}
            <div className="result-card">
              <div className="result-title-row">
                <div>
                  <span className="result-kicker">YOUR STRENGTHS</span>
                  <h3>Skills matching the job</h3>
                </div>
                <span className="result-count result-count-green">
                  {matchedSkills.length} matched
                </span>
              </div>

              <div className="tag-list">
                {matchedSkills.length ? (
                  matchedSkills.map((skill) => (
                    <span className="tag tag-match" key={skill}>
                      ✓ {skill}
                    </span>
                  ))
                ) : (
                  <p>
                    No matching skills were detected. This may reflect
                    the current keyword-based analysis.
                  </p>
                )}
              </div>
            </div>

            {/* MISSING SKILLS */}
            <div className="result-card">
              <div className="result-title-row">
                <div>
                  <span className="result-kicker">AREAS TO IMPROVE</span>
                  <h3>Skills to develop</h3>
                </div>
                <span className="result-count result-count-orange">
                  {missingSkills.length} missing
                </span>
              </div>

              <div className="tag-list">
                {missingSkills.length ? (
                  missingSkills.map((skill) => (
                    <span className="tag tag-missing" key={skill}>
                      + {skill}
                    </span>
                  ))
                ) : (
                  <p>
                    No missing skills were identified from the
                    supported skill list.
                  </p>
                )}
              </div>
            </div>

            {/* PRIORITIES */}
            <div className="result-card">
              <div className="result-title-row">
                <div>
                  <span className="result-kicker">YOUR NEXT STEPS</span>
                  <h3>Skill development priorities</h3>
                </div>
                <span className="result-count">
                  {priorities.length} priorities
                </span>
              </div>

              <p className="priority-description">
                Focus on skills mentioned most frequently in your
                target job description.
              </p>

              {priorities.length ? (
                <div className="priority-list">
                  {priorities.map((item) => (
                    <div className="priority-item" key={item.skill}>
                      <div className="priority-skill">
                        <strong>{item.skill}</strong>
                        <span
                          className={`priority-badge priority-${(
                            item.priority || "low"
                          ).toLowerCase()}`}
                        >
                          {item.priority} Priority
                        </span>
                      </div>

                      <span className="priority-mentions">
                        Mentioned {item.mentions}{" "}
                        {item.mentions === 1 ? "time" : "times"} in
                        the job description
                      </span>
                    </div>
                  ))}
                </div>
              ) : (
                <p>
                  No missing skills to prioritize. Analyze a resume
                  against a job description to see priorities.
                </p>
              )}
            </div>

            {/* SECTION CHECKLIST */}
            <div className="result-card">
              <div className="result-title-row">
                <div>
                  <span className="result-kicker">RESUME QUALITY</span>
                  <h3>Resume section checklist</h3>
                </div>
              </div>

              <ul className="section-list">
                {sections.map((section) => (
                  <li key={section.name}>
                    <span>{section.name}</span>
                    <span
                      className={
                        section.found
                          ? "status-found"
                          : "status-missing"
                      }
                    >
                      {section.found ? "✓ Found" : "Not detected"}
                    </span>
                  </li>
                ))}
              </ul>
            </div>

            {/* TECHNICAL SKILLS */}
            <div className="result-card technical-analysis">
              <div className="result-title-row">
                <div>
                  <span className="result-kicker">TECHNICAL PROFILE</span>
                  <h3>Technical skill analysis</h3>
                </div>
              </div>

              <p className="priority-description">
                See which technical skills are detected in your
                resume and where you need improvement.
              </p>

              {technicalSkills.length ? (
                <div className="priority-list">
                  {technicalSkills.map((item) => (
                    <div className="priority-item" key={item.skill}>
                      <div className="priority-skill">
                        <strong>{item.skill}</strong>
                        <span className="skill-status">
                          {item.status}
                        </span>
                      </div>

                      <span className="priority-mentions">
                        {item.priority &&
                          item.priority.toLowerCase() !==
                            "not applicable" && (
                            <>
                              {item.priority} Priority
                              {item.mentions ? " · " : ""}
                            </>
                          )}

                        {item.mentions
                          ? `Mentioned ${item.mentions} ${
                              item.mentions === 1 ? "time" : "times"
                            } in the job description`
                          : ""}
                      </span>
                    </div>
                  ))}
                </div>
              ) : (
                <p>No technical skill analysis is available.</p>
              )}
            </div>

            {/* SOFT SKILLS */}
            <div className="result-card soft-analysis">
              <div className="result-title-row">
                <div>
                  <span className="result-kicker">PERSONAL STRENGTHS</span>
                  <h3>Soft skill analysis</h3>
                </div>
              </div>

              <p className="priority-description">
                Review the soft skills identified in your resume
                against the job requirements.
              </p>

              {softSkills.length ? (
                <div className="priority-list">
                  {softSkills.map((item) => (
                    <div className="priority-item" key={item.skill}>
                      <div className="priority-skill">
                        <strong>{item.skill}</strong>
                        <span className="skill-status">
                          {item.status}
                        </span>
                      </div>

                      <span className="priority-mentions">
                        {item.mentions
                          ? `Mentioned ${item.mentions} ${
                              item.mentions === 1 ? "time" : "times"
                            } in the job description`
                          : "Identified in job requirements"}
                      </span>
                    </div>
                  ))}
                </div>
              ) : (
                <p>
                  No soft skills were identified in the job requirements.
                </p>
              )}
            </div>

            {/* RECOMMENDATIONS */}
            <div className="result-card recommendations-card">
              <div className="result-title-row">
                <div>
                  <span className="result-kicker">CAREER GUIDANCE</span>
                  <h3>Personalized recommendations</h3>
                </div>
                <span className="recommendation-icon">✦</span>
              </div>

              {recommendations.length ? (
                <ul className="recommendation-list">
                  {recommendations.map((recommendation, index) => (
                    <li key={index}>{recommendation}</li>
                  ))}
                </ul>
              ) : (
                <p>No recommendations are available.</p>
              )}
            </div>

            {/* SCORE NOTE */}
            <div className="score-note">
              <strong>Understanding your scores</strong>
              <p>{result.score_note}</p>
            </div>

            {/* EXTRACTED TEXT */}
            <details className="result-card extracted-text">
              <summary>
                <span>View extracted resume text</span>
                <span className="details-hint">Optional</span>
              </summary>
              <pre>{result.extracted_text}</pre>
            </details>

            {/* INTERVIEW PREPARATION BUTTON */}
            <div className="interview-entry">
              <div>
                <span className="result-kicker">NEXT STEP</span>
                <h3>Ready to prepare for your interview?</h3>
                <p>
                  Practice personalized interview questions based on your
                  resume and target job description.
                </p>
              </div>

              <button
                className="analyze-button"
                type="button"
                onClick={() => setCurrentView("interview")}
              >
                Prepare for Interview
                <span>→</span>
              </button>
            </div>
          </section>
        )}

        <footer>
          <p>PathPilot</p>
          <span>
            AI-Powered Resume and Placement Assistant
            <br />
            Designed to support your next career step.
          </span>
        </footer>
      </main>
    </div>
  );
}

export default App;
