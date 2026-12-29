from typing import List

from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, Field


class ResumeData(BaseModel):
    name: str
    skills: List[str]
    experience_years: float = Field(ge=0)
    education: str


class JDData(BaseModel):
    required_skills: List[str]
    min_experience: float = Field(ge=0)
    role: str
    education_requirement: str


class InterviewQuestions(BaseModel):
    questions: List[str]


class HiringPipeline:
    def __init__(self, api_key: str):
        self.llm = ChatGoogleGenerativeAI(
            model="gemini-2.5-flash",
            temperature=0.2,
            google_api_key=api_key,
        )

    def extract_resume(self, resume_text: str) -> dict:
        structured_llm = self.llm.with_structured_output(ResumeData)
        result = structured_llm.invoke(
            f"Extract structured resume data from:\n{resume_text}"
        )
        return result.model_dump()

    def analyze_job_description(self, jd_text: str) -> dict:
        structured_llm = self.llm.with_structured_output(JDData)
        result = structured_llm.invoke(
            "Extract structured job requirements from the job description below. "
            "Set education_requirement to the explicitly stated minimum education "
            "level, or an empty string if there is no explicit minimum. Do not infer "
            "an education requirement.\n"
            f"{jd_text}"
        )
        return result.model_dump()

    def generate_interview_questions(
        self,
        resume_data: dict,
        jd_data: dict,
    ) -> List[str]:
        structured_llm = self.llm.with_structured_output(InterviewQuestions)
        result = structured_llm.invoke(
            f"""
        Based on resume and job description,
        generate 5 personalized technical interview questions.
        Resume: {resume_data}
        Job: {jd_data}
        """
        )
        return result.questions

    def generate_summary(self, prompt: str) -> str:
        return self.llm.invoke(prompt).content
