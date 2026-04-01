import io
import json
import re
from typing import List, Dict, TypedDict, Any, Callable, Optional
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


def parse_resume_markdown(markdown_text: str) -> Dict[str, Any]:
    """Parse markdown resume content into resilient structured sections."""
    lines = markdown_text.splitlines()
    data: Dict[str, Any] = {
        "name": "",
        "contact": [],
        "summary": [],
        "experience": [],
        "projects": [],
        "skills": [],
    }

    section_aliases = {
        "summary": "summary",
        "professional summary": "summary",
        "profile": "summary",
        "experience": "experience",
        "work experience": "experience",
        "employment": "experience",
        "projects": "projects",
        "project experience": "projects",
        "skills": "skills",
        "technical skills": "skills",
        "core skills": "skills",
    }

    current_section: Optional[str] = None
    seen_heading = False

    for raw in lines:
        line = raw.strip()
        if not line:
            continue

        heading_match = re.match(r"^#{1,6}\s*(.+?)\s*$", line)
        if heading_match:
            heading = heading_match.group(1).strip().lower().rstrip(":")
            current_section = section_aliases.get(heading)
            seen_heading = True
            continue

        if line.lower().startswith(("name:", "full name:")) and not data["name"]:
            data["name"] = line.split(":", 1)[1].strip()
            continue

        if line.startswith("- ") and current_section:
            data[current_section].append(line)
            continue

        if current_section:
            data[current_section].append(line)
            continue

        # Pre-heading content handling: infer header/contact gracefully.
        if not seen_heading and not data["name"] and len(line.split()) <= 8 and ":" not in line and not line.startswith("- "):
            data["name"] = line
        else:
            data["contact"].append(line)

    return data

class ResumeProcessor:
    def __init__(self, api_key: str):
        self.llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", google_api_key=api_key)

    def _parse_json_response(self, content: str, fallback: Dict[str, Any]) -> Dict[str, Any]:
        cleaned = content.replace("```json", "").replace("```", "").strip()
        try:
            return json.loads(cleaned)
        except json.JSONDecodeError:
            start = cleaned.find("{")
            end = cleaned.rfind("}")
            if start != -1 and end != -1 and end > start:
                try:
                    return json.loads(cleaned[start:end + 1])
                except json.JSONDecodeError:
                    return fallback
            return fallback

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
        return self._parse_json_response(response.content, {"score": 0, "reasoning": "Error parsing LLM response"})

    def extract_jd_targets(self, jd: str) -> Dict[str, List[str]]:
        prompt = PromptTemplate(
            template="""You are the Extractor agent in a resume optimization pipeline.
Analyze the job description and return STRICT JSON with this exact schema:
{{
  "must_have_skills": ["..."],
  "soft_skills": ["..."],
  "action_verbs": ["..."]
}}
Rules:
- Include only high-signal items from the JD.
- Keep each item concise and deduplicated.
- Return JSON only.

Job Description:
{jd}""",
            input_variables=["jd"]
        )
        chain = prompt | self.llm
        response = chain.invoke({"jd": jd})
        fallback = {"must_have_skills": [], "soft_skills": [], "action_verbs": []}
        data = self._parse_json_response(response.content, fallback)
        return {
            "must_have_skills": data.get("must_have_skills", []),
            "soft_skills": data.get("soft_skills", []),
            "action_verbs": data.get("action_verbs", []),
        }

    def run_matchmaker(
        self,
        resume_text: str,
        project_texts: List[str],
        jd: str,
        jd_analysis: Dict[str, List[str]],
        feedback: str = "",
    ) -> str:
        combined_context = f"Current Resume:\n{resume_text}\n\nRelevant Project Info:\n" + "\n".join(project_texts)
        must_have = ", ".join(jd_analysis.get("must_have_skills", []))
        soft = ", ".join(jd_analysis.get("soft_skills", []))
        verbs = ", ".join(jd_analysis.get("action_verbs", []))
        feedback_prompt = f"\nFeedback: {feedback}" if feedback else ""

        prompt = PromptTemplate(
            template="""You are the Matchmaker agent.
Rewrite the resume to maximize keyword alignment with the JD while staying truthful.

Must-have keywords to include explicitly: {must_have}
Soft skills to reflect naturally: {soft}
Action verbs to prefer where appropriate: {verbs}
Job Description: {jd}
Source Material: {context}
{feedback_prompt}

Rules:
- Prioritize exact inclusion of must-have keywords.
- Keep claims grounded in provided source material.
- Output clean markdown resume with sections: Summary, Experience, Projects, Skills.
- Return only the resume markdown.
""",
            input_variables=["must_have", "soft", "verbs", "jd", "context", "feedback_prompt"]
        )
        chain = prompt | self.llm
        response = chain.invoke(
            {
                "must_have": must_have,
                "soft": soft,
                "verbs": verbs,
                "jd": jd,
                "context": combined_context,
                "feedback_prompt": feedback_prompt,
            }
        )
        return response.content

    def run_stylist(
        self,
        keyword_optimized_resume: str,
        jd_analysis: Dict[str, List[str]],
        feedback: str = "",
    ) -> str:
        must_have = jd_analysis.get("must_have_skills", [])
        keywords_guardrail = "\n".join([f"- {k}" for k in must_have])
        feedback_prompt = f"\nFeedback: {feedback}" if feedback else ""
        prompt = PromptTemplate(
            template="""You are the Stylist agent.
Improve readability, confidence, and professional tone while preserving ATS strength.

Resume draft:
{resume}

Keywords that MUST remain present (do not remove):
{keywords_guardrail}
{feedback_prompt}

Rules:
- Never remove any listed must-have keyword.
- Improve flow, clarity, and concision.
- Keep factual content consistent.
- Return only polished markdown resume.
""",
            input_variables=["resume", "keywords_guardrail", "feedback_prompt"]
        )
        chain = prompt | self.llm
        response = chain.invoke(
            {
                "resume": keyword_optimized_resume,
                "keywords_guardrail": keywords_guardrail,
                "feedback_prompt": feedback_prompt,
            }
        )
        return response.content

    def evaluate_with_orchestrator(
        self,
        jd: str,
        jd_analysis: Dict[str, List[str]],
        styled_resume: str,
    ) -> Dict[str, Any]:
        prompt = PromptTemplate(
            template="""You are the Orchestrator agent for resume quality control.
Evaluate the resume against the JD and return STRICT JSON:
{{
  "keyword_density": 0,
  "readability": 0,
  "ats_score": 0,
  "overall": 0,
  "route_decision": "end|keywords_missing|readability_low",
  "feedback": "short actionable guidance"
}}

Scoring:
- keyword_density: keyword retention/presence from must-have skills.
- readability: clarity, professionalism, natural tone.
- ats_score: machine-scannable structure and ATS friendliness.
- overall: overall quality 0-100.

Routing rules:
- route_decision = "end" when overall >= 90 and no major gaps.
- route_decision = "keywords_missing" when keyword coverage/density is the main issue.
- route_decision = "readability_low" when tone/readability is the main issue.

Job Description:
{jd}

Must-have skills:
{must_have}

Resume:
{resume}
""",
            input_variables=["jd", "must_have", "resume"]
        )
        chain = prompt | self.llm
        response = chain.invoke(
            {
                "jd": jd,
                "must_have": ", ".join(jd_analysis.get("must_have_skills", [])),
                "resume": styled_resume,
            }
        )
        fallback = {
            "keyword_density": 0,
            "readability": 0,
            "ats_score": 0,
            "overall": 0,
            "route_decision": "keywords_missing",
            "feedback": "Evaluation parsing failed. Improve keyword coverage and readability.",
        }
        data = self._parse_json_response(response.content, fallback)
        return {
            "keyword_density": int(data.get("keyword_density", 0)),
            "readability": int(data.get("readability", 0)),
            "ats_score": int(data.get("ats_score", 0)),
            "overall": int(data.get("overall", 0)),
            "route_decision": data.get("route_decision", "keywords_missing"),
            "feedback": data.get("feedback", ""),
        }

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

    def optimize_resume(
        self,
        resume_text: str,
        project_texts: List[str],
        jd: str,
        keywords: Dict[str, int],
        on_progress: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> Dict:
        class State(TypedDict):
            resume_text: str
            project_texts: List[str]
            jd: str
            keywords: Dict[str, int]
            jd_analysis: Dict[str, List[str]]
            keyword_optimized_resume: str
            styled_resume: str
            final_resume: str
            orchestrator_scores: Dict[str, int]
            route_decision: str
            old_score: int
            new_resume: str
            new_score: int
            iteration: int
            max_iterations: int
            feedback: str

        def emit_progress(event: Dict[str, Any]) -> None:
            if not on_progress:
                return
            try:
                on_progress(event)
            except Exception:
                # Keep optimization resilient if UI callback fails.
                pass

        def extractor_node(state: State):
            jd_analysis = self.extract_jd_targets(state["jd"])
            initial_score = self.score_resume(state["keywords"], state["resume_text"], [])
            emit_progress(
                {
                    "event": "step_complete",
                    "step": "extractor",
                    "iteration": state.get("iteration", 0) + 1,
                    "max_iterations": state.get("max_iterations", 3),
                    "message": "Analyzed job description targets.",
                }
            )
            return {"jd_analysis": jd_analysis, "old_score": initial_score.get("score", 0)}

        def matchmaker_node(state: State):
            base_resume = state.get("final_resume") or state.get("styled_resume") or state.get("resume_text", "")
            keyword_optimized_resume = self.run_matchmaker(
                base_resume,
                state["project_texts"],
                state["jd"],
                state["jd_analysis"],
                state.get("feedback", ""),
            )
            emit_progress(
                {
                    "event": "step_complete",
                    "step": "matchmaker",
                    "iteration": state.get("iteration", 0) + 1,
                    "max_iterations": state.get("max_iterations", 3),
                    "message": "Optimized keyword alignment for this draft.",
                    "feedback": state.get("feedback", ""),
                }
            )
            return {"keyword_optimized_resume": keyword_optimized_resume}

        def stylist_node(state: State):
            # On readability retries, continue polishing the latest styled draft.
            base_resume = (
                state.get("final_resume")
                or state.get("styled_resume")
                or state.get("keyword_optimized_resume")
                or state.get("resume_text", "")
            )
            styled_resume = self.run_stylist(
                base_resume,
                state["jd_analysis"],
                state.get("feedback", ""),
            )
            iteration = state.get("iteration", 0) + 1
            emit_progress(
                {
                    "event": "step_complete",
                    "step": "stylist",
                    "iteration": iteration,
                    "max_iterations": state.get("max_iterations", 3),
                    "message": "Improved readability and professional tone.",
                    "feedback": state.get("feedback", ""),
                }
            )
            return {"styled_resume": styled_resume, "final_resume": styled_resume, "iteration": iteration}

        def orchestrator_node(state: State):
            evaluation = self.evaluate_with_orchestrator(
                state["jd"],
                state["jd_analysis"],
                state.get("styled_resume") or state.get("resume_text", ""),
            )
            scores = {
                "keyword_density": evaluation.get("keyword_density", 0),
                "readability": evaluation.get("readability", 0),
                "ats_score": evaluation.get("ats_score", 0),
                "overall": evaluation.get("overall", 0),
            }
            route = evaluation.get("route_decision", "keywords_missing")
            if scores["overall"] >= 90:
                route = "end"
            emit_progress(
                {
                    "event": "step_complete",
                    "step": "orchestrator",
                    "iteration": state.get("iteration", 0),
                    "max_iterations": state.get("max_iterations", 3),
                    "route_decision": route,
                    "scores": scores,
                    "message": "Evaluated draft and selected next route.",
                    "feedback": evaluation.get("feedback", ""),
                }
            )
            return {
                "orchestrator_scores": scores,
                "route_decision": route,
                "feedback": evaluation.get("feedback", ""),
                "new_score": scores["overall"],
                "new_resume": state.get("final_resume") or state.get("styled_resume") or state.get("resume_text", ""),
            }

        def route_from_orchestrator(state: State):
            if state.get("iteration", 0) >= state.get("max_iterations", 3):
                return END
            route = state.get("route_decision", "keywords_missing")
            if route == "end":
                return END
            if route == "readability_low":
                return "stylist"
            return "matchmaker"

        workflow = StateGraph(State)

        workflow.add_node("extractor_node", extractor_node)
        workflow.add_node("matchmaker_node", matchmaker_node)
        workflow.add_node("stylist_node", stylist_node)
        workflow.add_node("orchestrator_node", orchestrator_node)

        workflow.add_edge(START, "extractor_node")
        workflow.add_edge("extractor_node", "matchmaker_node")
        workflow.add_edge("matchmaker_node", "stylist_node")
        workflow.add_edge("stylist_node", "orchestrator_node")
        workflow.add_conditional_edges(
            "orchestrator_node",
            route_from_orchestrator,
            {END: END, "matchmaker": "matchmaker_node", "stylist": "stylist_node"},
        )
        
        app = workflow.compile()
        
        initial_state = {
            "resume_text": resume_text,
            "project_texts": project_texts,
            "jd": jd,
            "keywords": keywords,
            "jd_analysis": {"must_have_skills": [], "soft_skills": [], "action_verbs": []},
            "keyword_optimized_resume": "",
            "styled_resume": "",
            "final_resume": "",
            "orchestrator_scores": {"keyword_density": 0, "readability": 0, "ats_score": 0, "overall": 0},
            "route_decision": "",
            "old_score": 0,
            "new_resume": "",
            "new_score": 0,
            "iteration": 0,
            "max_iterations": 3,
            "feedback": ""
        }
        
        result = app.invoke(initial_state)
        emit_progress(
            {
                "event": "workflow_complete",
                "step": "complete",
                "iteration": result.get("iteration", 0),
                "max_iterations": initial_state["max_iterations"],
                "route_decision": result.get("route_decision", "end"),
                "message": "Resume optimization complete.",
                "new_score": result.get("new_score", 0),
            }
        )
        
        return {
            "old_score": result["old_score"],
            "new_score": result["new_score"],
            "new_resume": result.get("final_resume") or result["new_resume"],
            "iterations": result["iteration"]
        }
