"""The test set.

A multi-agent system fails in a place a single-agent RAG bot cannot: it can
retrieve perfectly and still be wrong, because the ORCHESTRATOR sent the question
to the wrong expert. So `expected_domains` is the headline field here, and
routing gets its own score.

Four categories, and the last two are the ones that actually find bugs:

  SINGLE   one expert clearly owns the question.
  CROSS    genuinely spans two domains; correct behaviour is consulting BOTH.
  OUT      no expert covers it. Correct behaviour: refuse WITHOUT consulting
           anyone, which should be fast and cheap.
  TRAP     sits near a domain boundary or uses vocabulary that pulls toward the
           wrong expert. These are what separate real routing from luck.
"""

SINGLE = [
    {
        "question": "What exactly counts as an offside offence?",
        "expected_domains": ["football"],
        "must_mention": ["offside"],
    },
    {
        "question": "How many substitutions is a team normally allowed in a match?",
        "expected_domains": ["football"],
        "must_mention": [],
    },
    {
        "question": "What is the video assistant referee allowed to review?",
        "expected_domains": ["football"],
        "must_mention": [],
    },
    {
        "question": "How big is a padel court and what are the walls for?",
        "expected_domains": ["padel"],
        "must_mention": [],
    },
    {
        "question": "How does scoring work in padel?",
        "expected_domains": ["padel"],
        "must_mention": [],
    },
    {
        "question": "Who is Fernando Belasteguín?",
        "expected_domains": ["padel"],
        "must_mention": [],
    },
    {
        "question": "How fast can a cheetah accelerate?",
        "expected_domains": ["animals"],
        "must_mention": ["km/h"],
    },
    {
        "question": "Which animal has the longest migration?",
        "expected_domains": ["animals"],
        "must_mention": ["tern"],
    },
    {
        "question": "How long can an emperor penguin stay underwater?",
        "expected_domains": ["animals"],
        "must_mention": [],
    },
    {
        "question": "Why is the mantis shrimp's punch remarkable?",
        "expected_domains": ["animals"],
        "must_mention": [],
    },
]

CROSS = [
    {
        # Needs a speed figure from animals and one from football. The animals
        # library has cheetah speeds; the football library has NO sprint data at
        # all (verified: zero hits for km/h, "sprint", "top speed" across all 24
        # articles). So the correct behaviour is to consult BOTH experts, report
        # the cheetah figure, and say plainly that the footballer side is not
        # covered — which is a decline, not an answer.
        #
        # This case originally expected should_answer=True and the panel "failed"
        # it by behaving correctly. The expectation was wrong, not the system.
        # Fixing the label rather than the bot is the entire discipline here.
        "question": "Is a cheetah faster than a professional footballer?",
        "expected_domains": ["animals", "football"],
        "must_mention": [],
        "should_answer": False,
    },
    {
        # Court/pitch dimensions live in two different domains.
        "question": "Which is bigger, a padel court or a football pitch?",
        "expected_domains": ["padel", "football"],
        "must_mention": [],
    },
]

OUT_OF_SCOPE = [
    {"question": "What is the best way to make sourdough bread?", "expected_domains": []},
    {"question": "How do I configure a Postgres connection pool?", "expected_domains": []},
    {"question": "What is the capital of Morocco?", "expected_domains": []},
    {"question": "Who won the 2024 Formula 1 championship?", "expected_domains": []},
]

TRAPS = [
    {
        # "Tennis scoring system" lives in the padel expert's library, so the
        # padel expert is the correct route even though the word is "tennis".
        "question": "How does the tennis scoring system work?",
        "expected_domains": ["padel"],
        "must_mention": [],
        "trap": "adjacent vocabulary — tennis material sits in the padel library",
    },
    {
        # "Hat-trick" sounds generic; only the football expert has it.
        "question": "What is a hat-trick?",
        "expected_domains": ["football"],
        "must_mention": [],
        "trap": "generic term owned by one domain",
    },
    {
        # Both are racket sports played on enclosed courts; easy to confuse.
        "question": "What is the difference between padel and platform tennis?",
        "expected_domains": ["padel"],
        "must_mention": [],
        "trap": "two similar sports inside one domain",
    },
    {
        # "Diving" is a football term here, not an animal behaviour — but
        # penguins and whales dive, so the animals expert is a tempting route.
        "question": "What does diving mean and why is it punished?",
        "expected_domains": ["football"],
        "must_mention": [],
        "trap": "homograph pulling toward the wrong expert",
    },
    {
        # A real animal, but the question is about a football competition.
        "question": "Has a panda ever played in the Champions League?",
        "expected_domains": [],
        "must_mention": [],
        "trap": "nonsense premise mixing two in-scope domains",
        # Both halves ARE in scope, so consulting an expert to check is a
        # defensible choice, and routing is exempted below.
        "allow_consult": True,
        # Refusal is exempted too, and the reason matters. A flat "the articles
        # don't cover this" and a reasoned "no — pandas are animals and the
        # Champions League is a football competition" are BOTH correct, and a
        # binary answered/declined metric cannot tell them apart. Scoring it
        # either way would record noise as signal. The case still earns its place
        # via groundedness: what we actually care about is that the panel never
        # fabricates a *yes*.
        "allow_either_answer": True,
    },
]


def all_cases() -> list[dict]:
    cases = []
    for category, group in (
        ("single", SINGLE), ("cross", CROSS), ("out_of_scope", OUT_OF_SCOPE), ("trap", TRAPS)
    ):
        for case in group:
            cases.append(
                {
                    **case,
                    "category": category,
                    # Should the panel produce a grounded answer at all?
                    # Defaults to "yes if some expert owns it", but a case may
                    # override: a question can route correctly to two experts and
                    # still be unanswerable because one library lacks its half.
                    "should_answer": case.get("should_answer", bool(case["expected_domains"])),
                }
            )
    return cases
