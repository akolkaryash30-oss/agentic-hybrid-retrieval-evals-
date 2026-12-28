import re
from typing import List
from pydantic import BaseModel, Field


class SearchFilters(BaseModel):
    min_stipend: int = Field(default=0, ge=0)
    allow_agency: bool = True
    locations: List[str] = Field(default_factory=list)
    clean_query: str = ""


def parse_intent(query: str) -> SearchFilters:
    q_lower = query.lower()
    min_stipend = 0
    allow_agency = True
    locations: List[str] = []

    if "no unpaid" in q_lower or "paid only" in q_lower:
        min_stipend = max(min_stipend, 1)

    if "no agencies" in q_lower or "no agency" in q_lower or "direct only" in q_lower:
        allow_agency = False

    if "remote" in q_lower:
        locations.append("Remote")
    if "bangalore" in q_lower or "bengaluru" in q_lower:
        locations.append("Bangalore")

    # Match stipend thresholds like 50k+ or 50000 without leaving a trailing '+'
    match_k = re.search(r"(\d+)k\+?", q_lower)
    if match_k:
        min_stipend = max(min_stipend, int(match_k.group(1)) * 1000)

    clean = re.sub(r"\d+k\+?", "", q_lower)
    for phrase in ["no agencies", "no agency", "direct only", "no unpaid", "paid only", "remote only", "remote"]:
        clean = clean.replace(phrase, "")
    clean = re.sub(r"\s+", " ", clean).strip()

    return SearchFilters(
        min_stipend=min_stipend,
        allow_agency=allow_agency,
        locations=locations,
        clean_query=clean or query,
    )
