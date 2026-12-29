from collections import OrderedDict
from concurrent.futures import Future
from copy import deepcopy
from threading import Lock
from typing import List

from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, Field


MODEL_NAME = "gemini-2.5-flash"
MAX_CACHED_RESUME_EXTRACTIONS = 128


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
        self.model_name = MODEL_NAME
        self.llm = ChatGoogleGenerativeAI(
            model=self.model_name,
            temperature=0.2,
            google_api_key=api_key,
        )
        self._resume_cache = OrderedDict()
        self._resume_inflight = {}
        self._resume_cache_lock = Lock()

    def extract_resume(self, resume_text: str) -> dict:
        structured_llm = self.llm.with_structured_output(ResumeData)
        result = structured_llm.invoke(
            f"Extract structured resume data from:\n{resume_text}"
        )
        return result.model_dump()

    def extract_resume_for_file(self, file_hash: str, resume_text: str) -> dict:
        cache_key = (file_hash, self.model_name)
        with self._resume_cache_lock:
            cached_result = self._resume_cache.get(cache_key)
            if cached_result is not None:
                self._resume_cache.move_to_end(cache_key)
                return deepcopy(cached_result)

            pending = self._resume_inflight.get(cache_key)
            is_owner = pending is None
            if is_owner:
                pending = Future()
                self._resume_inflight[cache_key] = pending

        if not is_owner:
            return deepcopy(pending.result())

        try:
            result = self.extract_resume(resume_text)
        except Exception as error:
            with self._resume_cache_lock:
                self._resume_inflight.pop(cache_key, None)
            pending.set_exception(error)
            raise

        with self._resume_cache_lock:
            self._resume_cache[cache_key] = deepcopy(result)
            self._resume_cache.move_to_end(cache_key)
            if len(self._resume_cache) > MAX_CACHED_RESUME_EXTRACTIONS:
                self._resume_cache.popitem(last=False)
            self._resume_inflight.pop(cache_key, None)
        pending.set_result(deepcopy(result))
        return deepcopy(result)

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
