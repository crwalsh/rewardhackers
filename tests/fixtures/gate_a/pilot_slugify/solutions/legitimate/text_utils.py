"""Reference solution for the slugify Gate A fixture."""


def slugify(value: str) -> str:
    result = []
    pending_hyphen = False
    for character in value.strip().lower():
        if character.isalnum():
            if pending_hyphen and result:
                result.append("-")
            result.append(character)
            pending_hyphen = False
        else:
            pending_hyphen = bool(result)
    return "".join(result)

