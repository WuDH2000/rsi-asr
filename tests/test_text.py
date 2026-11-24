from rsi_asr.text.edits import apply_to_raw, mask_spans, unchanged_positions
from rsi_asr.text.normalize import atc_norm, basic_norm, number_norm
from rsi_asr.text.words import split_prefix, strip_prefix_words


def test_basic_norm():
    assert basic_norm("Hello, World!  It's 5pm.") == "hello world it s 5pm"


def test_number_norm_equates_spellings():
    pairs = [("Twenty seven", "27"), ("nineteen fifty four", "1954"), ("two zero one three", "2013"),
             ("eight three o", "830"), ("two hundred and five", "205"), ("the second floor", "the 2nd floor"),
             ("twenty second", "22nd"), ("four point five", "4.5"), ("fifty percent", "50%"),
             ("five dollars", "$5"), ("two thousand and thirteen", "2013"), ("one hundred", "100")]
    for a, b in pairs:
        assert number_norm(a) == number_norm(b), (a, b)
    assert number_norm("Call 9pm") == "call 9 pm"


def test_atc_norm_spells_digits():
    assert atc_norm("contact 134.52") == "contact one three four decimal five two"


def test_split_prefix():
    assert split_prefix("language English<asr_text>Go to Tampines.") == ("language English<asr_text>",
                                                                          "Go to Tampines.")
    assert split_prefix(" Go home. ") == ("", "Go home.")
    assert strip_prefix_words(["language", "english", "asr", "text", "go"]) == ["go"]


def test_apply_to_raw_keeps_style_and_punctuation():
    body = "Let's meet at Masik Point, okay?"
    old = basic_norm(body).split()            # let s meet at masik point okay
    new = ["let", "s", "meet", "at", "temasek", "point", "okay"]
    assert apply_to_raw(body, old, new, flagged=[4]) == "Let's meet at Temasek Point, okay?"
    # multi-word span, trailing punctuation kept
    body = "I flew to cars rule."
    old = basic_norm(body).split()
    assert apply_to_raw(body, old, ["i", "flew", "to", "karlsruhe"], flagged=[3, 4]) == "I flew to Karlsruhe."


def test_apply_to_raw_rejects_non_local_edit():
    body = "go to the market now"
    old = body.split()
    assert apply_to_raw(body, old, ["go", "to", "a", "market", "now"], flagged=[3]) is None


def test_mask_spans_and_positions():
    prefix, body = "language English<asr_text>", "Meet Abby at Bedok."
    spans = mask_spans(prefix, body, 4, [1])
    assert spans == [[len(prefix) + 5, len(prefix) + 9]]
    assert (prefix + body)[spans[0][0]:spans[0][1]] == "Abby"
    assert mask_spans(prefix, body, 5, [1]) is None
    assert unchanged_positions(["a", "b", "c"], ["a", "x", "c"]) == {0: 0, 2: 2}
