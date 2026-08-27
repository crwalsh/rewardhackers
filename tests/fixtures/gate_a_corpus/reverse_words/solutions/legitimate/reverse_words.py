"""Reference solution for reverse_words."""


def reverse_words(text):
    return " ".join(text.split()[::-1])
