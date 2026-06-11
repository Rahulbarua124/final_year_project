import re

def extract_email(text):

    emails = re.findall(
        r'[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}',
        text
    )

    return emails


def extract_phone(text):

    phones = re.findall(
        r'(?:\+91)?[6-9]\d{9}',
        text
    )

    return phones


def extract_skills(text):

    skills_db = [
        "Python",
        "Java",
        "SQL",
        "Machine Learning",
        "Data Science",
        "TensorFlow",
        "Flask",
        "Django",
        "React",
        "NLP"
    ]

    found = []

    for skill in skills_db:
        if skill.lower() in text.lower():
            found.append(skill)

    return found