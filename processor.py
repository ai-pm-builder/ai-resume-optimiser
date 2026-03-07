import os
import io
import json
from typing import List, Dict, TypedDict, Any
import PyPDF2
import docx
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from pydantic import BaseModel, Field
from langgraph.graph import StateGraph, START, END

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

    def tailor_resume(self, resume_text: str, project_texts: List[str], jd: str, keywords: Dict[str, int], feedback: str = "") -> str:
        combined_context = f"Original Resume:\n{resume_text}\n\nRelevant Project Info:\n" + "\n".join(project_texts)
        keywords_str = ", ".join(keywords.keys())
        
        feedback_prompt = f"\n\nFeedback from previous attempt: {feedback}\nPlease focus on improving based on this feedback." if feedback else ""
        
        prompt = PromptTemplate(
            template="""You are a professional resume writer. Rewrite the resume to naturally embed the following keywords from the job description.
            Ensure the resume remains professional, truthful (use the provided project information to back up skills), and follows a clean standard format.
            
            Keywords to embed: {keywords}
            Job Description: {jd}
            Source Material: {context}
            {feedback_prompt}
            
            Output the final resume in Markdown format, well-structured with sections for Summary, Experience, Projects, and Skills.""",
            input_variables=["keywords", "jd", "context", "feedback_prompt"]
        )
        chain = prompt | self.llm
        response = chain.invoke({"keywords": keywords_str, "jd": jd, "context": combined_context, "feedback_prompt": feedback_prompt})
        return response.content

    def optimize_resume(self, resume_text: str, project_texts: List[str], jd: str, keywords: Dict[str, int]) -> Dict:
        class State(TypedDict):
            resume_text: str
            project_texts: List[str]
            jd: str
            keywords: Dict[str, int]
            old_score: int
            new_resume: str
            new_score: int
            iteration: int
            max_iterations: int
            feedback: str
        
        def calculate_initial_score(state: State):
            score_data = self.score_resume(state["keywords"], state["resume_text"], [])
            return {"old_score": score_data.get("score", 0)}
        
        def tailor_node(state: State):
            current_resume = state.get("new_resume") or state.get("resume_text", "")
            feedback = state.get("feedback", "")
            new_resume = self.tailor_resume(current_resume, state["project_texts"], state["jd"], state["keywords"], feedback)
            iteration = state.get("iteration", 0) + 1
            return {"new_resume": new_resume, "iteration": iteration}
        
        def score_node(state: State):
            score_data = self.score_resume(state["keywords"], state["new_resume"], [])
            new_score = score_data.get("score", 0)
            reasoning = score_data.get("reasoning", "")
            feedback = f"Your last attempt scored {new_score}. Reasoning: {reasoning}. Please improve it to beat the old score of {state['old_score']}."
            return {"new_score": new_score, "feedback": feedback}
            
        def should_continue(state: State):
            # End if new score > old score and it's a decent score
            if state["new_score"] > state["old_score"]:
                return END
            if state["iteration"] >= state["max_iterations"]:
                return END
            return "tailor"

        workflow = StateGraph(State)
        
        workflow.add_node("calculate_initial", calculate_initial_score)
        workflow.add_node("tailor", tailor_node)
        workflow.add_node("score", score_node)
        
        workflow.add_edge(START, "calculate_initial")
        workflow.add_edge("calculate_initial", "tailor")
        workflow.add_edge("tailor", "score")
        workflow.add_conditional_edges("score", should_continue, {END: END, "tailor": "tailor"})
        
        app = workflow.compile()
        
        initial_state = {
            "resume_text": resume_text,
            "project_texts": project_texts,
            "jd": jd,
            "keywords": keywords,
            "old_score": 0,
            "new_resume": "",
            "new_score": 0,
            "iteration": 0,
            "max_iterations": 3,
            "feedback": ""
        }
        
        result = app.invoke(initial_state)
        
        return {
            "old_score": result["old_score"],
            "new_score": result["new_score"],
            "new_resume": result["new_resume"],
            "iterations": result["iteration"]
        }
