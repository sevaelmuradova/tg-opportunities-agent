"""A made-up example user for the tests and pipeline_test.py (not a real person).

The real users' profiles live in the database (/start). The tests rely on: age 19, gap year,
Uzbekistan, ML-related interests (age-range, gap-year, country and fit checks).
"""
from models import UserProfile

SAMPLE_PROFILE = UserProfile(
    location="Uzbekistan",
    age=19,
    education_level="gap_year",
    fields_of_interest=["ML", "AI", "data science", "robotics", "research opportunities"],
    skills=["Python", "PyTorch", "SQL"],
    languages=["Uzbek", "Russian", "English"],
    max_application_fee=10.0,
    no_fee_preferred=True,
    goals=(
        "Wants international ML/AI programs, research internships and competitions; on a gap year "
        "before university, looking for experience that strengthens applications."
    ),
)
