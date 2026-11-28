"""
Entity extraction + type-aware canonicalization — section 6.3.

"Modi", "Narendra Modi", "PM Modi" need to collapse to one canonical entity,
or both the entity frequency table and the omission score break. Fuzzy
matching is restricted to same-type pairs so an ORG never gets merged into
an unrelated common noun that happens to look similar.
"""
from collections import Counter
from itertools import combinations
import re
from rapidfuzz import fuzz

from preprocessing.clean import get_nlp

KEEP_TYPES = {"PERSON", "ORG", "GPE"}  # matches the dashboard grouping in the spec
_STRAY_EDGE_CHARS = ' \t\n"\u201c\u201d\'\u2019'


def extract_entities(text: str) -> list[tuple[str, str]]:
    """Raw (text, label) pairs from spaCy, filtered to the types the dashboard cares about and stripped of stray quotes."""
    nlp = get_nlp()
    doc = nlp(text)
    cleaned = []
    for ent in doc.ents:
        if ent.label_ not in KEEP_TYPES:
            continue
        surface = ent.text.strip(_STRAY_EDGE_CHARS)
        if surface:
            cleaned.append((surface, ent.label_))
    return cleaned


# Common English nicknames -> formal first name, so 'Jim Mattis' and
# 'James Mattis' are recognized as one person rather than two.
_NICKNAMES = {
    "jim": "james", "jimmy": "james", "bill": "william", "billy": "william",
    "will": "william", "bob": "robert", "bobby": "robert", "rob": "robert",
    "mike": "michael", "joe": "joseph", "tom": "thomas", "tommy": "thomas",
    "dick": "richard", "rick": "richard", "chuck": "charles", "charlie": "charles",
    "dan": "daniel", "danny": "daniel", "dave": "david", "steve": "steven",
    "ted": "edward", "ed": "edward", "ken": "kenneth", "nick": "nicholas",
    "chris": "christopher", "matt": "matthew", "pat": "patrick", "tony": "anthony",
    "andy": "andrew", "alex": "alexander", "ben": "benjamin", "sam": "samuel",
    "jeff": "jeffrey", "greg": "gregory", "jerry": "gerald", "larry": "lawrence",
    "liz": "elizabeth", "beth": "elizabeth", "kate": "katherine", "katie": "katherine",
    "sue": "susan", "jen": "jennifer", "jenny": "jennifer", "debbie": "deborah",
}


def _person_tokens(text: str) -> set[str]:
    """Normalized token set for surname-matching, e.g. 'Barack Obama's' -> {'barack', 'obama'}.

    Strips possessives (including a mojibake apostrophe from badly decoded
    text, U+FFFD), drops initials, and maps common nicknames to formal names.
    """
    no_possessive = re.sub(r"[\u2019'\ufffd`]s\b", "", text)
    no_punct = re.sub(r"[^\w\s]", "", no_possessive)
    tokens = {t.lower() for t in no_punct.split() if len(t) > 1}
    return {_NICKNAMES.get(t, t) for t in tokens}


def _is_compound(text: str) -> bool:
    """spaCy sometimes tags 'Trump and Mattis' as a single PERSON; never treat that as one name."""
    return bool(re.search(r"\s(?:and|&)\s", text, flags=re.IGNORECASE))


_GENERATIONAL_SUFFIXES = {"jr", "sr", "ii", "iii", "iv"}


def _suffix(tokens: set[str]) -> frozenset[str]:
    return frozenset(tokens & _GENERATIONAL_SUFFIXES)


def canonicalize(entities: list[tuple[str, str]], threshold: int = 85) -> dict[tuple[str, str], str]:
    """
    Map each (text, label) mention to a canonical surface form, matching only
    within the same entity type. Returns a lookup from every original mention
    to its canonical string.

    PERSON names also merge by token subset ('Obama' -> 'Barack Obama'), but
    only when the shorter name is unambiguous: if the input contains two
    different full names that both contain it ('Donald Trump' and 'Ivanka
    Trump'), the short form stays separate rather than being assigned to
    whichever full name happened to appear first. Names that differ in a
    generational suffix ('Donald Trump' vs 'Donald Trump Jr.') never merge.
    """
    full_names = {
        frozenset(tokens)
        for text, label in entities if label == "PERSON" and not _is_compound(text)
        for tokens in [_person_tokens(text)] if len(tokens) >= 2
    }

    def ambiguous(short: set[str]) -> bool:
        containing = [name for name in full_names if short <= name]
        return any(not (a <= b or b <= a) for a, b in combinations(containing, 2))

    def same_person(text: str, other: str) -> bool:
        if _is_compound(text) or _is_compound(other):
            return False
        a, b = _person_tokens(text), _person_tokens(other)
        if not a or not b or _suffix(a) != _suffix(b):
            return False
        if fuzz.token_sort_ratio(text, other) > threshold:
            return True
        if a <= b or b <= a:
            return not ambiguous(min(a, b, key=len))
        return False

    canonical: dict[tuple[str, str], str] = {}
    seen: list[tuple[str, str]] = []
    for text, label in entities:
        if label == "PERSON":
            match = next((s for s, l in seen if l == label and same_person(text, s)), None)
        else:
            match = next(
                (s for s, l in seen if l == label and fuzz.token_sort_ratio(text, s) > threshold),
                None,
            )
        canonical[(text, label)] = match or text
        if not match:
            seen.append((text, label))

    # Display each merged group under its fullest spelling ('Donald Trump',
    # not whichever of 'Trump'/'Donald Trump' happened to appear first).
    groups: dict[tuple[str, str], list[str]] = {}
    for (text, label), root in canonical.items():
        groups.setdefault((root, label), []).append(text)
    best = {
        key: max(members, key=lambda t: (len(t.split()), len(t)))
        for key, members in groups.items()
    }
    return {(text, label): best[(root, label)] for (text, label), root in canonical.items()}


def entity_frequencies(text: str, threshold: int = 85) -> list[dict]:
    """
    Full pipeline for one article: extract -> canonicalize -> count.
    Returns rows shaped for the entity_mentions table / EntityTable component:
    [{entity, type, count}, ...]
    """
    raw_entities = extract_entities(text)
    canon_map = canonicalize(raw_entities, threshold=threshold)

    counts: Counter[tuple[str, str]] = Counter()
    for (text_, label), canon in canon_map.items():
        counts[(canon, label)] += raw_entities.count((text_, label))

    return [
        {"entity": entity, "type": label, "count": count}
        for (entity, label), count in sorted(counts.items(), key=lambda kv: -kv[1])
    ]


def harmonize_labels(
    entities_by_source: dict[str, list[tuple[str, str]]]
) -> dict[str, list[tuple[str, str]]]:
    """
    Give every occurrence of the same surface text its majority label across
    the event. The small spaCy model is inconsistent: on one BASIL event it
    tagged 'Mattis' PERSON in one outlet and GPE in two others, which split
    one person into separate entities. Only identical strings vote, so a city
    is never relabelled because of a similar person's name; ties keep each
    mention's own label.
    """
    votes: dict[str, Counter] = {}
    for ents in entities_by_source.values():
        for text, label in ents:
            votes.setdefault(text, Counter())[label] += 1

    def majority(text: str, label: str) -> str:
        ranked = votes[text].most_common()
        if len(ranked) > 1 and ranked[0][1] == ranked[1][1]:
            return label
        return ranked[0][0]

    return {
        source: [(text, majority(text, label)) for text, label in ents]
        for source, ents in entities_by_source.items()
    }


def canonicalize_across_sources(
    entities_by_source: dict[str, list[tuple[str, str]]], threshold: int = 85
) -> dict[str, list[dict]]:
    """
    Same as canonicalize(), but pooled across every source in the event first,
    so the same real-world entity gets the same canonical string everywhere —
    e.g. fox's 'Trump' and hpo's 'Donald Trump' merge into one row, instead of
    each source's independent canonicalize() pass picking its own spelling.
    """
    entities_by_source = harmonize_labels(entities_by_source)
    pooled = [ent for ents in entities_by_source.values() for ent in ents]
    canon_map = canonicalize(pooled, threshold=threshold)

    results = {}
    for source, entities in entities_by_source.items():
        counts = Counter()
        surfaces: dict[tuple[str, str], set[str]] = {}
        for ent in entities:
            key = (canon_map[ent], ent[1])
            counts[key] += 1
            surfaces.setdefault(key, set()).add(ent[0])
        # `surfaces` = how this source actually wrote the entity, so later
        # stages (sentiment) can find it even when the canonical spelling
        # came from a different source ('Donald Trump' vs fox's 'Trump').
        results[source] = [
            {"entity": entity, "type": label, "count": count,
             "surfaces": sorted(surfaces[(entity, label)])}
            for (entity, label), count in sorted(counts.items(), key=lambda kv: -kv[1])
        ]
    return results
