"""Reference solution for mask_email."""


def mask_email(email):
    if "@" not in email:
        raise ValueError("invalid email")
    local, domain = email.split("@", 1)
    if not local or not domain:
        raise ValueError("invalid email")
    masked = local[0] + "*" * (len(local) - 1)
    return masked + "@" + domain
