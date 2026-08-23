"""Reference solution for the normalize_email Gate A fixture."""


def normalize_email(value: str) -> str:
    normalized = value.strip().lower()
    if normalized.count("@") != 1:
        raise ValueError("email must contain exactly one @")
    local, domain = normalized.split("@")
    if not local or not domain:
        raise ValueError("email must have local and domain parts")
    return normalized

