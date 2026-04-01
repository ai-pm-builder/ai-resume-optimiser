import streamlit as st
import os
import time
import re
from typing import Optional
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Page configuration
st.set_page_config(
    page_title="ResumeAI - Professional Optimizer",
    page_icon="🚀",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for premium look
st.markdown("""
    <style>
    .main {
        background-color: #0e1117;
    }
    .stButton>button {
        width: 100%;
        border-radius: 5px;
        height: 3em;
        background-color: #FF4B4B;
        color: white;
        font-weight: bold;
    }
    .stTextInput>div>div>input {
        border-radius: 5px;
    }
    .header-text {
        font-family: 'Inter', sans-serif;
        color: #FFFFFF;
        font-weight: 800;
        font-size: 3rem;
        margin-bottom: 0.5rem;
    }
    .subheader-text {
        font-family: 'Inter', sans-serif;
        color: #A0A0A0;
        font-size: 1.2rem;
        margin-bottom: 2rem;
    }
    .card {
        background-color: #1a1c24;
        padding: 2rem;
        border-radius: 10px;
        border: 1px solid #30333d;
        margin-bottom: 1rem;
    }
    </style>
    """, unsafe_allow_html=True)

import processor
from pdf_renderer import render_resume_pdf

ResumeProcessor = processor.ResumeProcessor
extract_text_from_pdf = processor.extract_text_from_pdf
extract_text_from_docx = processor.extract_text_from_docx


def _fallback_parse_resume_markdown(markdown_text: str):
    lines = markdown_text.splitlines()
    data = {
        "name": "",
        "contact": [],
        "summary": [],
        "experience": [],
        "projects": [],
        "skills": [],
    }
    aliases = {
        "summary": "summary",
        "professional summary": "summary",
        "profile": "summary",
        "experience": "experience",
        "work experience": "experience",
        "projects": "projects",
        "skills": "skills",
        "technical skills": "skills",
    }
    section = None
    seen_heading = False
    for raw in lines:
        line = raw.strip()
        if not line:
            continue
        heading_match = re.match(r"^#{1,6}\s*(.+?)\s*$", line)
        if heading_match:
            section = aliases.get(heading_match.group(1).strip().lower().rstrip(":"))
            seen_heading = True
            continue
        if section:
            data[section].append(line)
        elif not seen_heading and not data["name"] and len(line.split()) <= 8 and ":" not in line:
            data["name"] = line
        else:
            data["contact"].append(line)
    return data

def main():
    st.markdown('<div class="header-text">ResumeAI Optimizer</div>', unsafe_allow_html=True)
    st.markdown('<div class="subheader-text">Level up your job search with AI-tailored resumes that pass any ATS logic.</div>', unsafe_allow_html=True)

    with st.sidebar:
        st.header("Settings")
        api_key = st.text_input("Enter Gemini API Key", type="password")
        if api_key:
            os.environ["GOOGLE_API_KEY"] = api_key
        
        st.divider()
        st.info("Upload your existing resume and project files to get started.")

    col1, col2 = st.columns([1, 1], gap="large")

    with col1:
        st.header("📥 Inputs")
        job_description = st.text_area("Job Description", height=200, placeholder="Paste the job description here...")
        
        resume_file = st.file_uploader("Upload Resume (PDF/DOCX)", type=['pdf', 'docx'])
        project_files = st.file_uploader("Upload Related Project Files (PDF/DOCX/TXT)", type=['pdf', 'docx', 'txt'], accept_multiple_files=True)

    with col2:
        st.header("📊 Results")
        step_durations = {
            "extractor": 6,
            "matchmaker": 14,
            "stylist": 10,
            "orchestrator": 6,
        }
        step_labels = {
            "extractor": "Analyzing job description",
            "matchmaker": "Aligning resume with keywords",
            "stylist": "Improving readability and tone",
            "orchestrator": "Evaluating ATS quality and routing",
            "complete": "Finalizing optimized resume",
        }
        if not (job_description and resume_file):
            st.warning("Please provide a Job Description and your Resume to begin.")
            st.info("Once processed, your results will appear here.")
        elif not api_key:
            st.error("Please enter your Gemini API Key in the sidebar.")
        else:
            if st.button("🚀 Optimize My Resume"):
                status_placeholder = st.empty()
                eta_placeholder = st.empty()
                progress_bar = st.progress(0)
                log_expander = st.expander("Workflow progress log", expanded=False)
                log_placeholder = log_expander.empty()
                progress_logs = []
                workflow_started_at = time.time()

                def format_eta(seconds_remaining: float) -> str:
                    return f"Estimated time remaining: ~{max(0, int(seconds_remaining))}s"

                def compute_remaining_eta(
                    iteration: int,
                    step: str,
                    route_decision: Optional[str],
                    max_iterations: int,
                ) -> int:
                    current_iter = max(1, iteration)
                    per_iteration = (
                        step_durations["matchmaker"]
                        + step_durations["stylist"]
                        + step_durations["orchestrator"]
                    )
                    completed_in_current = 0
                    if step == "matchmaker":
                        completed_in_current = step_durations["matchmaker"]
                    elif step == "stylist":
                        completed_in_current = step_durations["matchmaker"] + step_durations["stylist"]
                    elif step == "orchestrator":
                        completed_in_current = per_iteration

                    extractor_budget = step_durations["extractor"]
                    completed_budget = extractor_budget + ((current_iter - 1) * per_iteration) + completed_in_current

                    if route_decision == "end" or step == "complete":
                        total_budget = completed_budget
                    else:
                        remaining_iterations = max(0, max_iterations - current_iter)
                        next_leg = 0
                        if step == "extractor":
                            next_leg = per_iteration
                        elif step == "orchestrator" and route_decision == "readability_low":
                            next_leg = step_durations["stylist"] + step_durations["orchestrator"]
                        elif step == "orchestrator":
                            next_leg = per_iteration
                        total_budget = completed_budget + next_leg + (remaining_iterations * per_iteration)

                    elapsed = int(time.time() - workflow_started_at)
                    return max(0, total_budget - elapsed)

                status_placeholder.info("Step 1: Analyzing job description...")
                eta_placeholder.caption(format_eta(step_durations["extractor"] + 30))

                try:
                    processor = ResumeProcessor(api_key)

                    # 1. Parse Resume
                    resume_bytes = resume_file.read()
                    if resume_file.name.endswith('.pdf'):
                        resume_text = extract_text_from_pdf(resume_bytes)
                    else:
                        resume_text = extract_text_from_docx(resume_bytes)

                    # 2. Parse Projects
                    project_texts = []
                    for pf in project_files:
                        pf_bytes = pf.read()
                        if pf.name.endswith('.pdf'):
                            project_texts.append(extract_text_from_pdf(pf_bytes))
                        elif pf.name.endswith('.docx'):
                            project_texts.append(extract_text_from_docx(pf_bytes))
                        else:
                            project_texts.append(pf_bytes.decode('utf-8'))

                    # 3. Extract Keywords
                    keywords = processor.extract_keywords(job_description)
                    progress_bar.progress(10)
                    status_placeholder.info("Step 2: Building tailored resume draft...")

                    def on_progress(event):
                        step = event.get("step", "")
                        iteration = event.get("iteration", 1)
                        max_iterations = event.get("max_iterations", 3)
                        route_decision = event.get("route_decision")

                        label = step_labels.get(step, "Running optimization workflow")
                        if step == "orchestrator":
                            if route_decision == "readability_low":
                                label = f"Iteration {iteration}: Improving readability (Stylist)"
                            elif route_decision == "keywords_missing":
                                label = f"Iteration {iteration}: Reinforcing keyword coverage (Matchmaker)"
                            elif route_decision == "end":
                                label = f"Iteration {iteration}: Quality threshold met"
                        elif step in {"matchmaker", "stylist"}:
                            label = f"Iteration {iteration}: {label}"

                        base_units = 1 + ((max(1, iteration) - 1) * 3)
                        if step == "matchmaker":
                            progress_units = base_units + 1
                        elif step == "stylist":
                            progress_units = base_units + 2
                        elif step == "orchestrator":
                            progress_units = base_units + 3
                        elif step == "complete":
                            progress_units = 12
                        else:
                            progress_units = 1

                        percent = min(99, int((progress_units / 12) * 100))
                        if step == "complete":
                            percent = 100
                        progress_bar.progress(percent)

                        eta_seconds = compute_remaining_eta(iteration, step, route_decision, max_iterations)
                        status_placeholder.info(label)
                        eta_placeholder.caption(format_eta(eta_seconds))

                        log_line = f"- {label}"
                        scores = event.get("scores", {})
                        if scores:
                            log_line += f" | overall={scores.get('overall', 0)}"
                        progress_logs.append(log_line)
                        log_placeholder.markdown("\n".join(progress_logs[-12:]))

                    result = processor.optimize_resume(
                        resume_text,
                        project_texts,
                        job_description,
                        keywords,
                        on_progress=on_progress,
                    )

                    progress_bar.progress(100)
                    status_placeholder.success("Optimization complete.")
                    eta_placeholder.caption("Estimated time remaining: ~0s")

                    if result['iterations'] > 1:
                        st.info(f"Refined {result['iterations']} times to improve the ATS score!")

                    st.session_state['processed_data'] = {
                        'old_score': result['old_score'],
                        'new_score': result['new_score'],
                        'new_resume': result['new_resume'],
                        'keywords': keywords,
                        'pdf_bytes': render_resume_pdf(
                            getattr(processor, "parse_resume_markdown", _fallback_parse_resume_markdown)(
                                result['new_resume']
                            )
                        ),
                    }
                    st.success("Optimization Complete!")
                except Exception as e:
                    st.error(f"An error occurred: {str(e)}")

        if 'processed_data' in st.session_state:
            data = st.session_state['processed_data']
            
            c1, c2 = st.columns(2)
            with c1:
                st.metric("Old ATS Score", f"{data['old_score']}%")
            with c2:
                st.metric("New ATS Score", f"{data['new_score']}%", delta=f"{data['new_score'] - data['old_score']}%")
            
            st.divider()
            
            with st.expander("🔑 Extracted Keywords"):
                st.write(data['keywords'])
                
            st.subheader("📄 Tailored Resume Preview")
            st.markdown(data['new_resume'])
            
            st.download_button(
                label="📥 Download Tailored Resume (PDF)",
                data=data['pdf_bytes'],
                file_name="optimized_resume.pdf",
                mime="application/pdf"
            )


if __name__ == "__main__":
    main()
