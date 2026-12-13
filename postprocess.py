import re
from difflib import SequenceMatcher


TOKEN_RE = re.compile(r"\S+")
NUMBER_RE = re.compile(r"\d+")
WORD_RE = re.compile(r"[а-яa-z]+", re.IGNORECASE)

NUMBER_WORDS = {
    "ноль", "один", "одна", "одно", "два", "две", "три", "четыре",
    "пять", "шесть", "семь", "восемь", "девять", "десять",
    "одиннадцать", "двенадцать", "тринадцать", "четырнадцать",
    "пятнадцать", "шестнадцать", "семнадцать", "восемнадцать",
    "девятнадцать", "двадцать", "тридцать", "сорок", "пятьдесят",
    "шестьдесят", "семьдесят", "восемьдесят", "девяносто",
    "сто", "двести", "триста", "четыреста", "пятьсот",
    "шестьсот", "семьсот", "восемьсот", "девятьсот",
    "трехсот", "трёхсот", "двухсот", "четырёхсот",
    "пятисот", "шестисот", "семисот", "восьмисот", "девятисот",
    "тысяча", "тысячи", "тысяч", "тысячу",
    "миллион", "миллиона", "миллионов",
    "миллиард", "миллиарда", "миллиардов",
    "сотен", "сотня", "сотни",
}

PRICE_SUFFIXES = (
    "руб",
    "рублей",
    "рубля",
    "тыс",
    "млн",
    "млрд",
)


def normalize_aggressive(text):
    text = text.lower().replace("ё", "е")
    return "".join(
        char
        for char in text
        if char.isalnum() or char == "₽"
    )


def number_signature(text):
    return tuple(NUMBER_RE.findall(text))


def word_signature(text):
    words = WORD_RE.findall(
        text.lower().replace("ё", "е")
    )
    return tuple(sorted(words))


def is_price_anchor(token):
    cleaned = (
        token.lower()
        .strip(".,;:!?()[]{}<>«»\"'")
        .replace("ё", "е")
    )

    if any(char.isdigit() for char in token):
        return True

    if any(symbol in token for symbol in ["₽", "$", "€"]):
        return True

    if cleaned in NUMBER_WORDS:
        return True

    if cleaned.endswith(PRICE_SUFFIXES):
        return True

    if cleaned.endswith("сот"):
        return True

    return False


def generate_candidates(text, radius=2, max_span=5):
    tokens = list(TOKEN_RE.finditer(text))

    anchors = [
        index
        for index, token in enumerate(tokens)
        if is_price_anchor(token.group())
    ]

    candidates = set()

    for anchor in anchors:
        start_min = max(0, anchor - radius)
        end_max = min(len(tokens), anchor + radius + 1)

        for start in range(start_min, anchor + 1):
            for end in range(anchor + 1, end_max + 1):
                if end - start > max_span:
                    continue

                start_pos = tokens[start].start()
                end_pos = tokens[end - 1].end()
                candidate = text[start_pos:end_pos].strip()

                if candidate:
                    candidates.add(candidate)

    return candidates


def similarity(left, right):
    return SequenceMatcher(None, left, right).ratio()


def best_candidate(prediction, candidates):
    return max(
        candidates,
        key=lambda candidate: (
            similarity(prediction, candidate),
            -len(candidate),
        ),
    )


def strict_snap(prediction, buyer_text):
    if prediction == "NONE" or prediction in buyer_text:
        return prediction

    candidates = generate_candidates(buyer_text)

    if not candidates:
        return prediction

    normalized_prediction = normalize_aggressive(prediction)

    exact_normalized = [
        candidate
        for candidate in candidates
        if normalize_aggressive(candidate) == normalized_prediction
    ]

    if exact_normalized:
        return best_candidate(
            prediction,
            exact_normalized,
        )

    prediction_numbers = number_signature(prediction)
    prediction_words = word_signature(prediction)

    same_parts = [
        candidate
        for candidate in candidates
        if number_signature(candidate) == prediction_numbers
        and word_signature(candidate) == prediction_words
        and prediction_words
    ]

    if same_parts:
        return best_candidate(prediction, same_parts)

    return prediction


def fuzzy_snap(prediction, buyer_text):
    strict_result = strict_snap(
        prediction,
        buyer_text,
    )

    if strict_result != prediction:
        return strict_result

    if prediction == "NONE" or prediction in buyer_text:
        return prediction

    candidates = generate_candidates(buyer_text)
    prediction_numbers = number_signature(prediction)

    scored = []

    for candidate in candidates:
        if number_signature(candidate) != prediction_numbers:
            continue

        score = similarity(prediction, candidate)
        scored.append((score, candidate))

    if not scored:
        return prediction

    scored.sort(reverse=True)

    best_score, best_text = scored[0]
    second_score = (
        scored[1][0]
        if len(scored) > 1
        else 0.0
    )

    if (
        best_score >= 0.88
        and best_score - second_score >= 0.02
    ):
        return best_text

    return prediction