"""Static, user-controlled support information for application integration."""
from dataclasses import dataclass

CHECKED_ON = "2026-12-09"
CANADA_SUPPORT = "https://www.canada.ca/en/public-health/services/mental-health-services/mental-health-get-help.html"


@dataclass(frozen=True)
class SupportResource:
    organization: str
    purpose: str
    url: str
    checked_on: str
    availability: str
    login_required: bool
    sources: tuple[str, ...]


RESOURCES = {
    "advisor": SupportResource(
        "Conestoga College", "Book a Student Success Advisor appointment",
        "https://successportal.conestogac.on.ca/", CHECKED_ON,
        "For registered students. Sign in with the college student email account and look for Student Success Advisor appointments. "
        "The authenticated calendar was outside the public verification scope.",
        True, ("https://lib.conestogac.on.ca/cctechorientation/ccportals",
               "https://orientation.conestogac.on.ca/services"),
    ),
    "counselling": SupportResource(
        "Conestoga College", "College counselling and wellness information",
        "https://studentsuccess.conestogac.on.ca/health-and-wellness", CHECKED_ON,
        "Counselling is by appointment for enrolled students living in Ontario. Same-day appointments may be available. "
        "The public page gives a booking email for use from a college account. Portal details require login.",
        False, ("https://studentsuccess.conestogac.on.ca/health-and-wellness",),
    ),
    "crisis": SupportResource(
        "9-8-8 Suicide Crisis Helpline", "Suicide crisis support in Canada", CANADA_SUPPORT, CHECKED_ON,
        "Call or text 9-8-8 across Canada at any time. English and French support is available.",
        False, (CANADA_SUPPORT,),
    ),
    "emergency": SupportResource(
        "Public Health Agency of Canada", "Emergency assistance for immediate danger or urgent medical support",
        CANADA_SUPPORT, CHECKED_ON, "In Canada, call 9-1-1 for immediate danger or urgent medical support.",
        False, (CANADA_SUPPORT,),
    ),
}


@dataclass(frozen=True)
class SupportTemplate:
    message: str
    resources: tuple[str, ...]


TEMPLATES = {
    "general_distress": SupportTemplate(
        "That sounds hard to deal with. If you’d like to talk with someone, Conestoga counselling may be a place to start. "
        "You can also choose to connect with a Student Success Advisor through the student portal.",
        ("counselling", "advisor"),
    ),
    "complex_administration": SupportTemplate(
        "A Student Success Advisor can help you work out which office can review your situation. "
        "If you’d like an appointment, sign in to the Student Success Portal with your college account.",
        ("advisor",),
    ),
    "service_unavailable": SupportTemplate(
        "I’m having trouble checking how to help right now. If you’d prefer to talk with someone, you can choose "
        "college counselling or sign in to book a Student Success Advisor appointment.",
        ("counselling", "advisor"),
    ),
    "emergency_information": SupportTemplate(
        "If you’re in immediate danger or need urgent medical help in Canada, call 9-1-1. "
        "If you’re thinking about suicide or worried about someone, you can call or text 9-8-8 at any time.",
        ("emergency", "crisis"),
    ),
}
