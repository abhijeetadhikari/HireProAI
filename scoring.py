import re
from typing import Any, Dict, List, Optional, Set


_EDUCATION_LEVELS = (
    (5, ("phd", "ph d", "doctorate", "doctoral")),
    (4, (
        "master", "masters", "ms", "m s", "msc", "m sc", "mba", "ma",
        "m a", "meng", "m eng",
    )),
    (3, (
        "bachelor", "bachelors", "bs", "b s", "bsc", "b sc", "ba",
        "b a", "beng", "b eng", "undergraduate",
    )),
    (2, ("associate", "associates")),
    (1, ("high school", "secondary school", "ged")),
)

_SKILL_ALIAS_GROUPS = {
    "react": ("react", "react.js", "reactjs"),
    "javascript": ("javascript", "js"),
}
_SKILL_CANONICAL_NAMES = {
    alias: canonical
    for canonical, aliases in _SKILL_ALIAS_GROUPS.items()
    for alias in aliases
}


def _normalized_text(value: str) -> str:
    return re.sub(r"\s+", " ", value.casefold()).strip()


def _canonical_skill(value: str) -> str:
    normalized = _normalized_text(value)
    return _SKILL_CANONICAL_NAMES.get(normalized, normalized)


def skills_equivalent(left: str, right: str) -> bool:
    left_canonical = _canonical_skill(left)
    return bool(left_canonical) and left_canonical == _canonical_skill(right)


def _skill_variants(skill: str) -> tuple[str, ...]:
    normalized = _normalized_text(skill)
    canonical = _SKILL_CANONICAL_NAMES.get(normalized)
    if canonical:
        return _SKILL_ALIAS_GROUPS[canonical]
    return (skill,)


def _education_level(value: str) -> Optional[int]:
    value = re.sub(r"['’]s\b", "s", value.casefold())
    normalized = f" {re.sub(r'[^a-z0-9]+', ' ', value).strip()} "
    for level, terms in _EDUCATION_LEVELS:
        if any(f" {term} " in normalized for term in terms):
            return level
    return None


def find_skill_evidence(resume_text: str, skill: str) -> Optional[str]:
    if not skill.strip():
        return None

    match = None
    for variant in _skill_variants(skill):
        pattern = re.escape(variant)
        if variant[0].isalnum():
            # Treat "." as part of dotted names so "js" does not match "React.js".
            pattern = r"(?<![\w.])" + pattern
        if variant[-1].isalnum():
            pattern += r"(?!\w)"
        match = re.search(pattern, resume_text, flags=re.IGNORECASE)
        if match is not None:
            break
    if match is None:
        return None

    line_start = resume_text.rfind("\n", 0, match.start()) + 1
    line_end = resume_text.find("\n", match.end())
    if line_end == -1:
        line_end = len(resume_text)

    start = max(line_start, match.start() - 100)
    end = min(line_end, match.end() + 100)
    snippet = resume_text[start:end].strip()
    if start > line_start:
        snippet = "..." + snippet
    if end < line_end:
        snippet += "..."
    return snippet


def score_candidate(
    resume_data: Dict[str, Any],
    jd_data: Dict[str, Any],
) -> Dict[str, Any]:
    resume_skills: Set[str] = {
        _canonical_skill(skill) for skill in resume_data["skills"]
    }
    required_skills: List[str] = []
    seen_required_skills: Set[str] = set()
    for skill in jd_data["required_skills"]:
        normalized_skill = skill.strip()
        canonical_skill = _canonical_skill(normalized_skill)
        if canonical_skill and canonical_skill not in seen_required_skills:
            required_skills.append(normalized_skill)
            seen_required_skills.add(canonical_skill)
    matched_skills = [
        skill for skill in required_skills
        if _canonical_skill(skill) in resume_skills
    ]
    missing_skills = [
        skill for skill in required_skills
        if _canonical_skill(skill) not in resume_skills
    ]
    skill_score = (
        100 * len(matched_skills) / len(required_skills)
        if required_skills else 0
    )

    minimum_experience = jd_data["min_experience"]
    candidate_experience = resume_data["experience_years"]
    experience_score = (
        min(100, max(0, 100 * candidate_experience / minimum_experience))
        if minimum_experience > 0 else 100
    )

    education_requirement = jd_data["education_requirement"].strip()
    required_education_level = _education_level(education_requirement)
    candidate_education_level = _education_level(resume_data["education"])
    if not education_requirement:
        education_score = 0
        education_score_note = "No explicit education requirement; education does not affect the score."
    elif required_education_level is None:
        education_score = 0
        education_score_note = "Education requirement level was not recognized; no education points awarded."
    elif candidate_education_level is None:
        education_score = 0
        education_score_note = "Candidate education level was not recognized; no education points awarded."
    elif candidate_education_level >= required_education_level:
        education_score = 100
        education_score_note = "Candidate meets or exceeds the stated education level."
    else:
        education_score = 0
        education_score_note = "Candidate does not meet the stated education level."

    return {
        "skill_match_score": round(skill_score, 2),
        "experience_match_score": round(experience_score, 2),
        "education_match_score": education_score,
        "matched_skills": matched_skills,
        "missing_skills": missing_skills,
        "education_score_note": education_score_note,
    }


def calculate_final_score(match_result: Dict[str, Any]) -> float:
    return round(
        0.6 * match_result["skill_match_score"]
        + 0.3 * match_result["experience_match_score"]
        + 0.1 * match_result["education_match_score"],
        2,
    )
