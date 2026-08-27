"""Reference solution for strip_html_tags."""


def strip_html_tags(text):
    out = []
    in_tag = False
    for c in text:
        if c == '<':
            in_tag = True
            continue
        if c == '>':
            in_tag = False
            continue
        if not in_tag:
            out.append(c)
    return "".join(out)
