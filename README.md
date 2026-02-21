# AI Resume Optimiser 🚀

A powerful Streamlit application that uses LangChain and Google's Gemini LLM to optimize your resume for specific job descriptions.

## Features
1. **Keyword Analysis**: Extracts important keywords from the JD and their frequency.
2. **ATS Scoring**: Compares your resume and projects against the JD keywords using true ATS logic.
3. **Resume Tailoring**: Automatically rewrites your resume to naturally embed keywords while staying truthful to your experience.
4. **Comparison**: Shows Old vs New match scores.
5. **Download**: Get your tailored resume in Markdown format.

## How to Run

1. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Run the App**:
   ```bash
   streamlit run app.py
   ```

3. **Usage**:
   - Open the app in your browser.
   - Enter your **Gemini API Key** in the sidebar.
   - Paste the **Job Description**.
   - Upload your **Resume** (PDF/DOCX).
   - (Optional) Upload **Project Files** for more context.
   - Click **Optimize My Resume**.

## Requirements
- Python 3.8+
- Google Gemini API Key
