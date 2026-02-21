import streamlit as st
import os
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

from processor import ResumeProcessor, extract_text_from_pdf, extract_text_from_docx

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
        if not (job_description and resume_file):
            st.warning("Please provide a Job Description and your Resume to begin.")
            st.info("Once processed, your results will appear here.")
        elif not api_key:
            st.error("Please enter your Gemini API Key in the sidebar.")
        else:
            if st.button("🚀 Optimize My Resume"):
                with st.spinner("Processing..."):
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
                        st.text("Step 1: Analyzing Job Description...")
                        keywords = processor.extract_keywords(job_description)
                        
                        # 4. Score Old Resume
                        st.text("Step 2: Calculating Initial ATS Score...")
                        old_score_data = processor.score_resume(keywords, resume_text, [])
                        
                        # 5. Tailor Resume
                        st.text("Step 3: Crafting Your Tailored Resume...")
                        new_resume = processor.tailor_resume(resume_text, project_texts, job_description, keywords)
                        
                        # 6. Score New Resume
                        st.text("Step 4: Final Validation...")
                        new_score_data = processor.score_resume(keywords, new_resume, [])

                        st.session_state['processed_data'] = {
                            'old_score': old_score_data['score'],
                            'new_score': new_score_data['score'],
                            'new_resume': new_resume,
                            'keywords': keywords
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
                label="📥 Download Tailored Resume",
                data=data['new_resume'],
                file_name="optimized_resume.md",
                mime="text/markdown"
            )


if __name__ == "__main__":
    main()
