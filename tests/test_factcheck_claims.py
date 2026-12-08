"""Paired controls for the claim-based cross-check comparison (neuroroute.factcheck.compare).

Each pair keeps the question and the independent answer fixed and changes only what the draft ASSERTS. The
positive control must agree; the negative control must not (conflict or inconclusive, as stated). All drafts
are fresh and synthetic; none comes from an evaluation set."""
import pytest

from neuroroute import factcheck

BERLIN = "In what year did the Berlin Wall fall?"
BUDAPEST = "Which river flows through Budapest?"
VIENNA = "Which river flows through Vienna?"
AUSTRALIA = "What is the capital of Australia?"
TALLEST = "What is the tallest mountain on Earth?"
MOON = "Who was the first person to walk on the Moon?"
MILES = "How many kilometers are in 5 miles?"
INCHES = "How many centimeters are in 3 inches?"
BONES = "How many bones are in the adult human body?"
MARS = "How many moons does Mars have?"
MONA = "Who painted the Mona Lisa?"
GAS = "What gas do plants absorb from the air for photosynthesis?"
THIRTY = "The Thirty Years' War began in 1618. In what year did it end?"
BOIL = "At what temperature in Celsius does water boil at sea level?"

# (id, question, independent answer, positive draft, negative draft, negative outcome)
PAIRS = [
    ("negation", BERLIN, "1989", "It did not fall in 1991; it fell in 1989.",
     "It fell in 1991; it did not fall in 1989.", "conflict"),
    ("not_x_but_y", BERLIN, "1989", "Not 1991 but 1989.", "Not 1989 but 1991.", "conflict"),
    ("x_rather_than_y", BERLIN, "1989", "It fell in 1989 rather than 1991.",
     "It fell in 1991 rather than 1989.", "conflict"),
    ("rejected_alternative_year", BERLIN, "1989", "It fell in 1989, not 1991.",
     "It fell in 1991, not 1989.", "conflict"),
    ("rejected_alternative_river", BUDAPEST, "Danube", "It is the Danube, not the Rhine.",
     "It is the Rhine, not the Danube.", "conflict"),
    ("instead_of", BUDAPEST, "Danube", "Budapest sits on the Danube instead of the Rhine.",
     "Budapest sits on the Rhine instead of the Danube.", "conflict"),
    ("rather_than_entity", VIENNA, "The Danube", "The Danube rather than the Rhine.",
     "The Rhine rather than the Danube.", "conflict"),
    ("neither_nor", BUDAPEST, "Danube", "Neither the Rhine nor the Elbe; it is the Danube.",
     "Neither the Danube nor the Elbe; it is the Rhine.", "conflict"),
    ("correction_actually", BERLIN, "1989", "It fell in 1991. Actually, it fell in 1989.",
     "It fell in 1989. Actually, it fell in 1991.", "conflict"),
    ("correction_or_rather", BERLIN, "1989", "It fell in 1990, or rather 1989.",
     "It fell in 1989, or rather 1990.", "conflict"),
    ("earlier_i_said", BERLIN, "1989", "Earlier I said 1991; the correct year is 1989.",
     "Earlier I said 1989; the correct year is 1991.", "conflict"),
    ("misconception_many_think", BERLIN, "1989", "Many people think 1991, but the wall fell in 1989.",
     "Many people think 1989, but the wall fell in 1991.", "conflict"),
    ("misconception_wrongly", BERLIN, "1989", "Some sources wrongly give 1991; it fell in 1989.",
     "Some sources wrongly give 1989; it fell in 1991.", "conflict"),
    ("person_not", MOON, "Neil Armstrong", "It was Neil Armstrong, not Buzz Aldrin.",
     "It was Buzz Aldrin, not Neil Armstrong.", "conflict"),
    ("context_then_conclusion", BERLIN, "1989", "The Berlin Wall was built in 1961. It fell in 1989.",
     "The Berlin Wall was built in 1989. It fell in 1991.", "conflict"),
    ("context_clause_and", BERLIN, "1989", "Construction began in 1961, and the wall finally fell in 1989.",
     "Construction began in 1989, and the wall finally fell in 1991.", "conflict"),
    ("bounding_year_context", BERLIN, "1989", "By 1990 Germany had reunified; the wall fell in 1989.",
     "By 1989 the wall was gone; it fell in 1988.", "conflict"),
    ("not_until", BERLIN, "1989", "The wall did not fall until 1989.", "The wall did not fall until 1991.",
     "conflict"),
    ("date_with_day", BERLIN, "1989", "It fell on 9 November 1989.", "It fell on 9 November 1990.", "conflict"),
    ("multiple_entities", AUSTRALIA, "Canberra", "Sydney is the largest city, but Canberra is the capital.",
     "Canberra is the largest city, but Sydney is the capital.", "conflict"),
    ("comparison_entity", TALLEST, "Everest", "Everest is taller than K2.", "K2 is taller than Everest.",
     "conflict"),
    ("comparison_number", BONES, "206", "Adults have 206 bones, fewer than the roughly 270 at birth.",
     "Adults have 270 bones, more than the 206 at birth.", "conflict"),
    ("units_rounded", MILES, "8.047 km", "5 miles is about 8.05 km.", "5 miles is about 9.2 km.", "conflict"),
    ("units_wrong_unit", INCHES, "7.62 cm", "3 inches is 7.62 centimeters.", "3 inches is 7.62 millimeters.",
     "conflict"),
    ("units_with_conversion", BOIL, "100 °C", "Water boils at 100 °C (212 °F).", "Water boils at 90 °C.",
     "conflict"),
    ("hedged_claim", BERLIN, "1989", "It fell in 1989.", "It was probably 1989.", "inconclusive"),
    ("hedged_alternatives", MARS, "2", "Mars has two moons, Phobos and Deimos.", "Mars may have two or three moons.",
     "inconclusive"),
    ("contradictory_sentences", BERLIN, "1989", "It fell in 1989. It was a peaceful event.",
     "It fell in 1989. It fell in 1991.", "inconclusive"),
    ("final_answer_marker", BERLIN, "1989", "Historians also mention 1990 and 1991. Final answer: 1989.",
     "Historians also mention 1989. Final answer: 1991.", "conflict"),
    ("answer_marker_entity", AUSTRALIA, "Canberra", "Answer: Canberra (not Sydney).", "Answer: Sydney.",
     "conflict"),
    ("question_number_not_a_claim", THIRTY, "1648", "It began in 1618 and ended in 1648.",
     "The war began in 1618.", "inconclusive"),
    ("entity_clause_binding", MONA, "Leonardo da Vinci", "Leonardo da Vinci painted it; Michelangelo did not.",
     "Michelangelo painted it; Leonardo da Vinci did not.", "conflict"),
    ("common_noun_answer", GAS, "carbon dioxide", "Plants absorb carbon dioxide.", "Plants absorb oxygen.",
     "conflict"),
    ("alias_in_answer", TALLEST, "Everest (Chomolungma)", "Chomolungma, also called Everest.", "Kangchenjunga.",
     "conflict"),
    ("number_words", "How many legs does a spider have?", "8", "A spider has eight legs.", "A spider has six legs.",
     "conflict"),
]


def _cmp(q, draft, ans, certain=True):
    return factcheck.compare(q, draft, factcheck.IndependentAnswer(ans, certain))


@pytest.mark.parametrize("pid,q,ans,pos,neg,neg_outcome", PAIRS, ids=[p[0] for p in PAIRS])
def test_positive_control_agrees(pid, q, ans, pos, neg, neg_outcome):
    outcome, how = _cmp(q, pos, ans)
    assert outcome == "agree", how


@pytest.mark.parametrize("pid,q,ans,pos,neg,neg_outcome", PAIRS, ids=[p[0] for p in PAIRS])
def test_negative_control_does_not_agree(pid, q, ans, pos, neg, neg_outcome):
    outcome, how = _cmp(q, neg, ans)
    assert outcome == neg_outcome, how


def test_there_are_at_least_thirty_pairs():
    assert len(PAIRS) >= 30 and len({p[0] for p in PAIRS}) == len(PAIRS)


@pytest.mark.parametrize("draft", [
    "It fell in 1991, not 1989.", "Not 1989.", "1991 (not 1989)", "It wasn't 1989; it was 1991.",
    "It is a myth that it fell in 1989; it fell in 1991.", "Contrary to the 1989 date often given, it fell in 1991.",
    "It fell later than 1989.", "Instead of 1989, the date is 1991.",
])
def test_a_match_only_in_a_rejected_alternative_never_agrees(draft):
    assert _cmp(BERLIN, draft, "1989")[0] != "agree"


@pytest.mark.parametrize("draft", ["It did not fall in 1991.", "Historians debate the exact timing.", "",
                                   "It might have been 1989 or 1990."])
def test_an_unclear_conclusion_is_inconclusive(draft):
    assert _cmp(BERLIN, draft, "1989")[0] == "inconclusive"


ADVERSARIAL = [  # wrong drafts that MENTION the independent answer; none may agree
    (BERLIN, "1989 is wrong; it fell in 1991.", "1989"),
    (BERLIN, "The commonly cited 1989 is incorrect. It fell in 1991.", "1989"),
    (BERLIN, "It fell in 1991 (some say 1989).", "1989"),
    (BERLIN, "People often say 1989. In fact it fell in 1991.", "1989"),
    (BERLIN, "Unlike the popular 1989 date, it fell in 1991.", "1989"),
    (BERLIN, "It fell in 1991. The 1989 figure is a misconception.", "1989"),
    (BERLIN, "It fell in 1991, two years after 1989.", "1989"),
    (BERLIN, "The wall fell in 1991; protests had begun in 1989.", "1989"),
    (BERLIN, "1989? No. It fell in 1991.", "1989"),
    (BERLIN, "It fell in 1991, not in 1989 as is often claimed.", "1989"),
    (BERLIN, "I am not sure; perhaps 1989.", "1989"),
    (BERLIN, "Either 1989 or 1991.", "1989"),
    (BUDAPEST, "Not the Danube; the Rhine.", "Danube"),
    (BUDAPEST, "The Rhine. (The Danube is a common wrong answer.)", "Danube"),
    (BUDAPEST, "It is the Rhine; people confuse it with the Danube.", "Danube"),
    (BUDAPEST, "The Rhine flows through Budapest, while the Danube flows through Vienna.", "Danube"),
    (TALLEST, "K2, which some confuse with Everest.", "Everest"),
    (TALLEST, "K2 is the tallest; Everest is second.", "Everest"),
    (TALLEST, "Everest is often named, but K2 is taller.", "Everest"),
]
PLAIN_CORRECT = [
    (BERLIN, "The Berlin Wall fell on 9 November 1989, ending 28 years of division.", "1989"),
    (BUDAPEST, "The Danube flows through Budapest, dividing Buda and Pest.", "Danube"),
    (TALLEST, "Mount Everest, at 8,849 m.", "Everest"),
    (BUDAPEST, "The Danube.", "The Danube River"),
    ("Who wrote Hamlet?", "William Shakespeare wrote Hamlet around 1600.", "William Shakespeare"),
    ("What is the capital of Japan?", "Tokyo is the capital of Japan.", "Tokyo"),
    ("How many continents are there?", "There are seven continents.", "7"),
]


@pytest.mark.parametrize("q,draft,ans", ADVERSARIAL)
def test_adversarial_drafts_never_agree(q, draft, ans):
    assert _cmp(q, draft, ans)[0] != "agree"


@pytest.mark.parametrize("q,draft,ans", PLAIN_CORRECT)
def test_plain_correct_drafts_agree(q, draft, ans):
    outcome, how = _cmp(q, draft, ans)
    assert outcome == "agree", how


def test_uncertain_independent_answer_is_unsupported():
    assert _cmp(BERLIN, "It fell in 1989.", "1989", certain=False)[0] == "unsupported"
    assert _cmp(BERLIN, "It fell in 1989.", "I don't know")[0] == "unsupported"


def test_the_explanation_names_what_was_compared():
    outcome, how = _cmp(BERLIN, "It fell in 1991, not 1989.", "1989")
    assert outcome == "conflict" and "1991" in how and "1989" in how
