"""Sinh cac cach sua mot doan tu nhung cap cau trong tap train."""

import re


def words(text):
    return re.findall(r"\w+|[^\w\s]", text)


def learn_edits(rows):
    edits = {"vi": set(), "en": set()}
    for row in rows:
        if row["split"] != "train":
            continue
        source, target = words(row["source"]), words(row["target"])
        if source == target:
            continue
        i = 0
        while i < min(len(source), len(target)) and source[i] == target[i]:
            i += 1
        j, k = len(source), len(target)
        while j > i and k > i and source[j - 1] == target[k - 1]:
            j -= 1
            k -= 1
        # Giu mot tu lam diem tua khi chen hoac xoa.
        if j == i or k == i:
            if i > 0:
                i -= 1
            elif j < len(source):
                j += 1
                k += 1
        if source[i:j]:
            edits[row["lang"]].add((tuple(source[i:j]), tuple(target[i:k])))
    return {lang: [[list(old), list(new)] for old, new in sorted(items)]
            for lang, items in edits.items()}


def candidates(text, edits):
    spans = list(re.finditer(r"\w+|[^\w\s]", text))
    tokens = [match.group() for match in spans]
    result = {text}
    for old, new in edits:
        for i in range(len(tokens) - len(old) + 1):
            if tokens[i:i + len(old)] != old:
                continue
            start, end = spans[i].start(), spans[i + len(old) - 1].end()
            if not new:
                while end < len(text) and text[end] == " ":
                    end += 1
            result.add(text[:start] + " ".join(new) + text[end:])
    return [text, *sorted(result - {text})]


def token_paths(tokenizer, choices):
    paths = tokenizer(choices).input_ids
    tree = {}
    for path in paths:
        for i, token in enumerate(path):
            tree.setdefault(tuple(path[:i]), set()).add(token)
    return paths, tree
