"""Reference solution for run_length_decode."""


def run_length_decode(text):
    out = []
    i = 0
    while i < len(text):
        j = i
        while text[j].isdigit():
            j += 1
        count = int(text[i:j])
        char = text[j]
        out.append(char * count)
        i = j + 1
    return "".join(out)
