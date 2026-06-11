def calculate_score(text):
    score = 0

    skills = [
        "python",
        "java",
        "machine learning",
        "data science",
        "sql",
        "tensorflow",
        "react",
        "flask",
        "django",
        "nlp"
    ]

    text = text.lower()

    for skill in skills:
        if skill in text:
            score += 10

    score += min(len(text.split()) // 20, 20)

    return min(score, 100)