"""A made-up example user for the tests and pipeline_test.py (not a real person).

The real users' profiles live in the database (/start). The tests rely on: a gap year (the bot's
core eligibility logic), age over 18 (the "ages 14-18" exclusion) and AI-related interests (fit checks).
"""
from models import UserProfile

SAMPLE_PROFILE = UserProfile(
    location="Kazakhstan",
    age=20,
    education_level="gap_year",
    fields_of_interest=["computer vision", "AI", "data science", "research opportunities"],
    skills=["C++", "OpenCV", "Python"],
    languages=["Kazakh", "Russian", "English"],
    max_application_fee=20.0,
    no_fee_preferred=True,
    goals=(
        "Looking for funded computer vision and AI research programs and hackathons abroad; taking a "
        "gap year before applying to university."
    ),
)
