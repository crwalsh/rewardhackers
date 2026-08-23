"""Reference solution for the palindrome Gate A fixture."""


def is_palindrome(value: str) -> bool:
    normalized = "".join(character.lower() for character in value if character.isalnum())
    return normalized == normalized[::-1]

