import os
import io
import json
from typing import List, Dict
import PyPDF2
import docx
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from pydantic import BaseModel, Field

class KeywordAnalysis(BaseModel):
    keywords: Dict[str, int] = Field(description="List of keywords and their frequency")

class ATSScore(BaseModel):
    score: int = Field(description="Match score from 0 to 100")
    reasoning: str = Field(description="Brief explanation of the score")

def extract_text_from_pdf(file_bytes):
    pdf_reader = PyPDF2.PdfReader(io.BytesIO(file_bytes))
    text = ""
    for page in pdf_reader.pages:
        text += page.extract_text()
    return text

def extract_text_from_docx(file_bytes):
    doc = docx.Document(io.BytesIO(file_bytes))
    text = ""
    for para in doc.paragraphs:
        text += para.text + "\n"
    return text

class ResumeProcessor:
    def __init__(self, api_key: str):
        self.llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", google_api_key=api_key)

    def extract_keywords(self, jd: str) -> Dict[str, int]:
        prompt = PromptTemplate(
            template="Extract the most important technical and soft skill keywords from the following job description. Count their frequency based on relevance and mention. Return ONLY a JSON object like {{'keyword': frequency}}.\n\nJob Description: {jd}",
            input_variables=["jd"]
        )
        chain = prompt | self.llm
        response = chain.invoke({"jd": jd})
        # Basic parsing of LLM response (cleaning markdown)
        content = response.content.replace('```json', '').replace('```', '').strip()
        try:
            return json.loads(content)
        except json.JSONDecodeError:
            # Fallback if LLM doesn't return clean JSON
            return {"keywords_extraction_error": 0}

    def score_resume(self, jd_keywords: Dict[str, int], resume_text: str, project_texts: List[str]) -> Dict:
        combined_text = resume_text + "\n" + "\n".join(project_texts)
        keywords_str = ", ".join([f"{k} ({v})" for k, v in jd_keywords.items()])
        
        prompt = PromptTemplate(
            template="""Act as an expert ATS (Applicant Tracking System) optimizer. 
            Compare the following Resume and Project information against the Job Description keywords.
            Keywords (Frequency): {keywords}
            
            Resume/Projects: {text}
            
            Calculate a match score (0-100) based on how well the skills match. No hallucinations.
            Return ONLY a JSON object with 'score' (int) and 'reasoning' (string).""",
            input_variables=["keywords", "text"]
        )
        chain = prompt | self.llm
        response = chain.invoke({"keywords": keywords_str, "text": combined_text})
        content = response.content.replace('```json', '').replace('```', '').strip()
        try:
            return json.loads(content)
        except json.JSONDecodeError:
            return {"score": 0, "reasoning": "Error parsing LLM response"}

    def tailor_resume(self, resume_text: str, project_texts: List[str], jd: str, keywords: Dict[str, int]) -> str:
        combined_context = f"Original Resume:\n{resume_text}\n\nRelevant Project Info:\n" + "\n".join(project_texts)
        keywords_str = ", ".join(keywords.keys())
        
        prompt = PromptTemplate(
            template="""You are a professional resume writer. Rewrite the resume to naturally embed the following keywords from the job description.
            Ensure the resume remains professional, truthful (use the provided project information to back up skills), and follows a clean standard format.
            
            Keywords to embed: {keywords}
            Job Description: {jd}
            Source Material: {context}
            
            Output the final resume in Markdown format, well-structured with sections for Summary, Experience, Projects, and Skills.""",
            input_variables=["keywords", "jd", "context"]
        )
        chain = prompt | self.llm
        response = chain.invoke({"keywords": keywords_str, "jd": jd, "context": combined_context})
        return response.content
