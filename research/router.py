"""Model routing: which model answers which question.

Two strategies (research/configs.py chooses between them):

- route(question): a router. Decides BEFORE running, from the question alone, and runs one model.
  It may not look at the dataset's metadata (category, answerable): in production nobody labels the questions.
- needs_escalation(result): a cascade. The cheap model answers first; cheap checks in code decide whether the answer
  is good enough, and if not, the same question runs again on the stronger model. A cascade pays twice for every
  question it escalates, so the checks must be cheap and must not escalate too often.

The checks may use what the run recorded (result["citations"], result["fetched"], result["report"]), never the
expected answer: in production there is none.
"""
import re

from research.corpus import corpus, tokens
from research.llm import GAP, MODELS, STOP, _match, split_parts
from research.pricing import HAIKU, SONNET


# Prices, fees and warranty terms: the topics that have a superseded document next to the current one
# (price-list-2024, warranty-2023). Haiku often misses that a document was superseded, and quotes the old value.
VERSIONED = re.compile(r"מחיר|עולה|עולות|עלות|עלויות|דמי |תוספת|אחריות")


def route(question: str) -> str:
    """Returns the model for this question: HAIKU for questions a small model handles well, SONNET otherwise.
    The rules come from where the all-Haiku configuration failed (runs/haiku.json), and read only the text."""
    if len(split_parts(question)) > 1:      # Haiku answers a multi-part question as if it had one part
        return SONNET
    # No rule for comparisons ("מה ההבדל בין..."): measured with and without it, the pass rate is the same and the cost is
    # higher. A comparison of prices or warranties is caught by VERSIONED anyway.
    if VERSIONED.search(question):
        return SONNET
    return HAIKU


def _claims(report: str) -> int:
    """How many sentences of the answer carry a citation (without the list of sources at the end)."""
    body = report.partition("מקורות:")[0]
    return len(re.findall(r"(?:\[\d+\])+", body))


# Words that say nothing about the topic of a part ("וכמה זמן לוקח הטיפול בכל אחת").
FILLER = set(tokens("בכל אחת אחד אחרת אם"))


def _ignored_part(question: str, report: str) -> str:
    """The first part of a multi-part question that the answer does not mention at all: none of its key words appear.
    Parts with a single key word ("ומה צריך לעשות") say too little to be checked this way."""
    words = set(tokens(report.partition("מקורות:")[0]))
    for part in split_parts(question):
        keys = set(tokens(part)) - STOP - MODELS - FILLER
        if len(keys) > 1 and not _match(keys, words):
            return part
    return ""


def needs_escalation(result: dict) -> tuple[bool, str]:
    """After the cheap model answered: should the question run again on the stronger model?
    Returns (True/False, the reason). Used by the "cascade" configuration (step 3c)."""
    question, report = result["question"], result["report"]
    docs = corpus().docs
    for c in result["citations"]:
        doc = docs.get(c["doc_id"])
        if doc is None or c["doc_id"] not in result["fetched"]:
            return True, f"cites a document it never opened: {c['doc_id']}"
        # a superseded document is fine only when the question asks about its period ("מדיניות 2023")
        if doc.status == "superseded" and not any(y in question for y in re.findall(r"20\d\d", doc.title + doc.id)):
            return True, f"cites a superseded document: {c['doc_id']}"
    parts, claims = len(split_parts(question)), _claims(report)
    if parts > 1 and claims < parts:
        return True, f"{claims} claims for {parts} parts of the question"
    if parts > 1 and (ignored := _ignored_part(question, report)):
        return True, f"the answer does not mention: {ignored}"
    # "I found no official source" is a good answer to a question with no source, so it does not escalate
    if claims == 0 and GAP not in report:
        return True, "no citations, and does not say that no source was found"
    return False, ""
