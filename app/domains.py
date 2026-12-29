"""The three knowledge domains, and the Wikipedia articles behind each one.

This is the only file you edit to retarget the whole project. Add a domain here,
rebuild the index, and an expert agent for it appears automatically — the
orchestrator discovers its roster from this registry rather than from a
hardcoded list of tools.

`description` is the most important field and it is prompt engineering, not
documentation. It is pasted verbatim into the orchestrator's prompt and is the
only thing the orchestrator has to route with. Vague descriptions produce vague
routing; describing what a domain does NOT cover is as useful as what it does.
"""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Domain:
    id: str
    label: str
    emoji: str
    description: str
    articles: list[str] = field(default_factory=list)


DOMAINS: dict[str, Domain] = {
    "football": Domain(
        id="football",
        label="Football (soccer)",
        emoji="⚽",
        description=(
            "Association football / soccer: the Laws of the Game and how they are applied "
            "(offside, penalties, free kicks, throw-ins, corners, VAR, the referee's role), "
            "tactics and formations, player positions, the pitch itself, and major "
            "competitions such as the World Cup, the Champions League and the Premier League. "
            "Covers only association football — NOT padel, tennis, or any racket sport."
        ),
        articles=[
            "Association football",
            "Laws of the Game (association football)",
            "Offside (association football)",
            "Penalty kick (association football)",
            "Video assistant referee",
            "Formation (association football)",
            "Association football positions",
            "Goalkeeper (association football)",
            "Referee (association football)",
            "Free kick (association football)",
            "Corner kick",
            "Throw-in",
            "FIFA World Cup",
            "UEFA Champions League",
            "Premier League",
            "Ballon d'Or",
            "Association football tactics",
            "Football pitch",
            "Shootout (sport)",
            "Substitute (association football)",
            "Hat-trick",
            "Away goals rule",
            "Association football culture",
            "Diving (association football)",
        ],
    ),
    "padel": Domain(
        id="padel",
        label="Padel",
        emoji="🎾",
        description=(
            "Padel: the racket sport played in pairs on an enclosed court with walls. "
            "Its rules and scoring, the court and equipment, how it differs from tennis, "
            "paddle tennis and platform tennis, the professional circuits (World Padel Tour, "
            "Premier Padel, the International Padel Federation), and leading professional "
            "players. Covers only padel and closely related racket sports — NOT football."
        ),
        articles=[
            "Padel",
            "Padel World Championship",
            "World Padel Tour",
            "Premier Padel",
            "International Padel Federation",
            "Paddle tennis",
            "Platform tennis",
            "Tennis scoring system",
            "Juan Lebrón",
            "Jim López",
            "Paquito Navarro",
            "Fernando Belasteguín",
            "Ariana Sánchez",
            "Gemma Triay",
        ],
    ),
    "animals": Domain(
        id="animals",
        label="Animal biology",
        emoji="🦎",
        description=(
            "Zoology and animal biology: individual species and what makes each remarkable — "
            "anatomy, behaviour, diet, habitat, lifespan, reproduction, speed and strength, "
            "conservation status. Includes mammals, birds, reptiles, amphibians, fish, "
            "cephalopods, insects and crustaceans. Covers wild animals and their biology — "
            "NOT sport of any kind."
        ),
        articles=[
            "Cheetah",
            "African bush elephant",
            "Blue whale",
            "Emperor penguin",
            "Octopus",
            "Western honey bee",
            "Peregrine falcon",
            "Axolotl",
            "Naked mole-rat",
            "Bowhead whale",
            "Mantis shrimp",
            "Arctic tern",
            "Komodo dragon",
            "Platypus",
            "Tardigrade",
            "Giant panda",
            "Honey badger",
            "Turritopsis dohrnii",
            "Alpheidae",
            "Sperm whale",
            "Monarch butterfly",
            "Electric eel",
            "Chameleon",
            "Pangolin",
            "Sloth",
        ],
    ),
}


def domain_ids() -> list[str]:
    return list(DOMAINS)


def get_domain(domain_id: str) -> Domain:
    if domain_id not in DOMAINS:
        raise KeyError(f"Unknown domain {domain_id!r}. Known: {', '.join(DOMAINS)}")
    return DOMAINS[domain_id]


def all_articles() -> list[tuple[str, str]]:
    """[(domain_id, article title)] across every domain."""
    return [(d.id, title) for d in DOMAINS.values() for title in d.articles]


def roster_for_prompt() -> str:
    """The expert roster, rendered for the orchestrator's system prompt."""
    return "\n\n".join(
        f"  ask_{d.id}_expert\n    {d.description}"
        for d in DOMAINS.values()
    )
