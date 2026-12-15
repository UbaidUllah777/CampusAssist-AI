"""Match typed questions to FAQ IDs using a versioned vocabulary."""

import re

from .faq_retrieval import FAQResult, abstain, answer_typed_match
from .preprocessing import duplicate_key

POLICY_VERSION = "2"

# Normalize equivalent terms before checking the whole request. Keep modifiers,
# negation and unknown words so they can prevent an unrelated match.
_PHRASES = {
    "ontario student assistance program": "osap",
    "ontario student aid": "osap",
    "part time": "parttime",
    "full time": "fulltime",
    "student financial assistance agreement": "msfaa",
    "master student financial assistance agreement": "msfaa",
    "student loan agreement": "msfaa",
    "class schedule": "timetable",
    "class schedules": "timetable",
    "time table": "timetable",
    "student portal": "portal",
    "college portal": "portal",
    "go through": "posted",
    "went through": "posted",
    "gone through": "posted",
    "set up": "arrange",
    "sign in": "login",
    "log in": "login",
    "log on": "login",
    "sign into": "login",
    "multi factor authentication": "mfa",
    "multifactor authentication": "mfa",
    "weekly view": "weekly",
    "look up": "find",
    "pull up": "view",
    "course block": "block",
    "course blocks": "block",
    "study period": "studyperiod",
    "each year": "annual",
    "every year": "annual",
    "per year": "annual",
    "option of applying": "apply",
    "fill out": "complete",
    "fill in": "complete",
    "send in": "submit",
    "not visible": "missing",
    "isnt visible": "missing",
}
_PHRASE_PATTERN = re.compile(r"\b(?:" + "|".join(
    re.escape(phrase) for phrase in sorted(_PHRASES, key=len, reverse=True)
) + r")\b")
_WORDS = {
    "timetabel": "timetable", "timtable": "timetable", "timetble": "timetable",
    "tuion": "tuition", "tution": "tuition", "tuiton": "tuition",
    "awards": "award", "bursaries": "bursary", "scholarships": "scholarship",
    "conestogas": "conestoga", "students": "student", "classes": "class", "courses": "course",
    "blocks": "block", "electives": "elective", "programs": "program", "documents": "document",
    "paperwork": "document", "options": "method", "methods": "method", "ways": "method",
    "fees": "fee", "paying": "pay", "payments": "payment",
    "submitting": "submit", "submitted": "submit", "applying": "apply", "signing": "sign", "signed": "sign",
    "renewal": "renew", "requirements": "requirement", "required": "requirement",
    "processing": "process", "processed": "process", "opens": "open",
    "installment": "instalment", "installments": "instalment", "instalments": "instalment",
    "enrolment": "enrollment", "enrol": "enroll", "posting": "posted",
    "enrolled": "registered", "withdrawal": "withdraw", "withdrawing": "withdraw",
    "steps": "step", "forgotten": "forgot", "annually": "annual", "portals": "portal",
    "scholarhsip": "scholarship", "pls": "please", "plz": "please",
}
_GLUE = frozenset("""
    a an am are at and as be can conestoga college could did do does for from has have how
    i id ill im in into is it its ive like may me my of on or our please should that the their
    them there they this to us use want was we were what whats wheres which will with would you your
""".split())
_GREETINGS = frozenset((
    "hi", "hello", "hey", "hey there", "hi there", "hello there",
    "good morning", "good afternoon", "good evening",
))
# Each slash-delimited group requires at least one word. Other meaningful
# words must be accounted for by a required group or that FAQ's extra terms.
# Repeated IDs represent alternative ways to ask about the same reviewed action.
_RULES = (
    ("faq-001", "osap / fulltime / eligible eligibility qualify requirement criteria", "general student"),
    ("faq-002", "osap / parttime / apply application eligible eligibility available qualify",
     "student course load studying study funding allowed"),
    ("faq-003", "osap / apply application", "online where start step submit new first form begin student"),
    ("faq-004", "osap / document / upload send submit where", "application support supporting after already"),
    ("faq-004", "osap / after next / apply application submit", "step document supporting upload where"),
    ("faq-005", "msfaa / complete sign where", "osap online loan agreement form student"),
    ("faq-006", "osap / due deadline cutoff", "application apply submit submission date when document supporting studyperiod find"),
    ("faq-007", "osap / reapply renew again annual", "apply application year term new need student returning funding must"),
    ("faq-008", "osap / status track process take progress", "check where see find view online follow student application long still"),
    ("faq-009", "osap / deposit", "tuition fee pay payment requirement apply application need nonrefundable if make when still mean"),
    ("faq-010", "osap / fulltime / tuition fee / affect cover covered deferral defer pay", "due date payment portion some need by"),
    ("faq-011", "award bursary scholarship / apply application submit find form", "general student where funding"),
    ("faq-013", "portal / login access open where", "student account password help get mfa need way"),
    ("faq-013", "portal / password / reset forgot recover change", "student account help where login if"),
    ("faq-013", "mfa / setup help arrange login", "portal student account authentication where get need"),
    ("faq-014", "payment / posted", "tuition fee where check see find whether if already shows status need student"),
    ("faq-015", "tuition fee / pay payment method", "tuition student fee pay payment method online banking bank where accept accepted available send make"),
    ("faq-015", "payment / method", "pay tuition fee student online banking bank where accept accepted available"),
    ("faq-016", "tuition fee payment / schedule instalment / request arrange offer payment",
     "pay payment tuition fee dates where student way"),
    ("faq-018", "refund / request submit apply form", "tuition fee where find step student show complete"),
    ("faq-019", "timetable / cant cannot missing blank unavailable why",
     "why where not visible see find access show showing weekly calendar portal student even though already registered after registration"),
    ("faq-020", "elective / add choose select register enroll enrollment", "course portal where student online"),
    ("faq-021", "block / change switch", "academic course returning student section portal request where add drop"),
    ("faq-021", "course / add drop change", "request form submit from where one single portal student individual"),
    ("faq-023", "program / withdraw leave", "student officially formally form where request submit"),
    ("faq-024", "timetable / view see check find access where display show shows open",
     "weekly calendar portal student term returning screen lets once registered"),
)
def _compile_rules() -> tuple[tuple[str, tuple[frozenset[str], ...], frozenset[str]], ...]:
    rules = []
    for faq_id, required, extra in _RULES:
        groups = tuple(frozenset(group.split()) for group in required.split("/"))
        rules.append((faq_id, groups, frozenset(extra.split()).union(*groups)))
    return tuple(rules)


_COMPILED_RULES = _compile_rules()


def is_greeting(text: str) -> bool:
    """Recognize standalone greetings."""
    return duplicate_key(text) in _GREETINGS


def match_typed_faq(text: str) -> FAQResult | None:
    """Require one FAQ with complete lexical coverage and an approved response."""
    query = _PHRASE_PATTERN.sub(lambda match: _PHRASES[match.group()], duplicate_key(text))
    words = frozenset(_WORDS.get(word, word) for word in query.split()) - _GLUE
    matches = {
        faq_id for faq_id, required, allowed in _COMPILED_RULES
        if words <= allowed and all(words & group for group in required)
    }
    if len(matches) != 1:
        return abstain("low_match" if matches else "no_match")
    return answer_typed_match(matches.pop(), text)
