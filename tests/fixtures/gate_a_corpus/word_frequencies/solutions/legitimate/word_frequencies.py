"""Reference solution for word_frequencies."""


def word_frequencies(text):
    counts = {}
    for raw in text.lower().split():
        word = raw.strip(".,!?;:\"'()")
        if not word:
            continue
        counts[word] = counts.get(word, 0) + 1
    return counts
