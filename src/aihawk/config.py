"""AIHawk's folder: the settings and everything it remembers about one person's search."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import yaml

CONFIG_FILE = "aihawk.yaml"
KEY_FILE = "key"
# The paid gateway upstream AIHawk was built on. Still usable: set base_url (or AIHAWK_BASE_URL) to it, and the models to
# upstream's (deepseek/deepseek-v4.1-flash, google/gemini-3.5-flash, typesafe/jev-1.14).
ORCAROUTER_BASE_URL = "https://api.orcarouter.ai/v1"
# This fork's default: Google Gemini's OpenAI-compatible endpoint, which has a free tier (a key from Google AI Studio).
# Any OpenAI-compatible endpoint works: Groq, OpenRouter, a local Ollama (http://localhost:11434/v1), and so on.
DEFAULT_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
BASE_URL_ENV = "AIHAWK_BASE_URL"
# The variables that may hold the model key; the first one set wins. The browser is given none of them.
KEY_ENV = "AIHAWK_API_KEY"
KEY_ENVS = (KEY_ENV, "GEMINI_API_KEY", "ORCAROUTER_API_KEY")
# Where a person gets a free key.
KEY_URL = "https://aistudio.google.com/apikey"
# Fills the forms and reads their screenshots. Gemini's "-latest" aliases follow Google's current models.
DEFAULT_MODEL = "gemini-flash-latest"
# For the plan and the other short calls of a search. A route that refuses the plan's schema falls back to the forms model.
# Free-tier quotas are per model, so the search's calls spread over a second model.
DEFAULT_QUICK_MODEL = "gemini-flash-lite-latest"
# Answers, for each posting, whether it is in line with the candidate, and how sure it is: that is the posting's score. On
# OrcaRouter it can be Jev (typesafe/jev-1.14); anywhere else an ordinary chat model scores: see scoring.py.
DEFAULT_DECISION_MODEL = "gemini-flash-lite-latest"
# The Hugging Face dataset the pipeline publishes to. It was GitHub's releases until 2026-11-08: see pipeline/publish.py.
# Set in the environment, an application is a trial: the form is filled and the send control named, and nothing is sent, nor
# counted. Read in one place, so what is sent and what is counted can never disagree about it.
DRY_RUN_ENV = "AIHAWK_DRY_RUN"
DEFAULT_DATABASE = "https://huggingface.co/datasets/feder-cr/jobs/resolve/main/library/manifest.json"
# The manifest of the layout before 2026-11-09, which a settings file may still name: it means the default now.
OLD_DATABASE = "https://huggingface.co/datasets/feder-cr/jobs/resolve/main/manifest.json"
# A search looks back this many days by default: the owner's decision of 2026-11-09. The database holds 60.
DEFAULT_MAX_AGE_DAYS = 15
# Sites whose postings a search leaves out unless filters.exclude_sites says otherwise. Welcome to the Jungle's links in the
# published database name the company by its internal reference (/companies/K2r7aw0/jobs/...), and the site answers 404 to
# every one of them (seen on 2026-12-09): each would only open a browser on an error page.
DEFAULT_EXCLUDE_SITES = ("welcometothejungle.com",)


class ConfigError(Exception):
    """aihawk.yaml or a file it needs says something that cannot be used."""


@dataclass(frozen=True)
class Form:
    """One wording a title may use for a node. The weight says how surely that exact wording means the job."""

    text: str
    weight: float = 1.0


@dataclass(frozen=True)
class Node:
    """One facet of the job, and the wordings that stand for it. The weight says how telling the facet is; 0 only conditions arcs."""

    id: str
    weight: float
    forms: tuple[Form, ...]


@dataclass(frozen=True)
class Arc:
    """When or unless a node (or a phrase) is in the title, scale the nodes named in `then`; "*" scales the whole title."""

    then: tuple[tuple[str, float], ...]
    when: str = ""
    unless: str = ""


@dataclass(frozen=True)
class Plan:
    nodes: tuple[Node, ...] = ()
    arcs: tuple[Arc, ...] = ()


@dataclass(frozen=True)
class Filters:
    include: tuple[str, ...] = ()
    exclude: tuple[str, ...] = ()
    locations: tuple[str, ...] = ()
    cities: tuple[str, ...] = ()
    countries: tuple[str, ...] = ()
    plan: Plan = field(default_factory=Plan)
    # Hosts whose postings are left out, matched with their subdomains: see DEFAULT_EXCLUDE_SITES.
    exclude_sites: tuple[str, ...] = ()

    def titles(self) -> str:
        """What a person reads as the job titles searched: the first wording of each of the plan's first nodes, not their ids."""
        nodes = [node for node in self.plan.nodes if node.forms][:3]
        return ", ".join(node.forms[0].text for node in nodes) or ", ".join(self.include[:3])


@dataclass(frozen=True)
class Config:
    workspace: Path
    goals: str = ""
    database: str = DEFAULT_DATABASE
    max_age_days: int = DEFAULT_MAX_AGE_DAYS
    model: str = DEFAULT_MODEL
    quick_model: str = DEFAULT_QUICK_MODEL
    decision_model: str = DEFAULT_DECISION_MODEL
    filters: Filters = field(default_factory=lambda: Filters(exclude_sites=DEFAULT_EXCLUDE_SITES))
    base_url: str = DEFAULT_BASE_URL

    @property
    def endpoint(self) -> str:
        """The AI service's address: AIHAWK_BASE_URL wins over the settings' base_url."""
        return os.environ.get(BASE_URL_ENV, "").strip() or self.base_url

    @property
    def cv(self) -> Path:
        return self.workspace / "cv.md"

    @property
    def answers_file(self) -> Path:
        """Where the answers were kept before they moved into the store: read once, to import them."""
        return self.workspace / "answers.yaml"

    @property
    def store_file(self) -> Path:
        return self.data_dir / "jobs.db"

    @property
    def data_dir(self) -> Path:
        return self.workspace / "data"

    @property
    def key_file(self) -> Path:
        return self.workspace / KEY_FILE

    @property
    def browser_profile(self) -> Path:
        """The one Firefox profile for everything the browser does: the person's sign-ins and the applications."""
        return self.workspace / "browser-profile"

    def api_key(self) -> str:
        """The model's key: from the environment, or the one the person typed in."""
        for name in KEY_ENVS:
            if from_environment := os.environ.get(name, "").strip():
                return from_environment
        return self.key_file.read_text(encoding="utf-8-sig").strip() if self.key_file.is_file() else ""

    def key_from_environment(self) -> bool:
        return any(os.environ.get(name, "").strip() for name in KEY_ENVS)

    def key_variable(self) -> str:
        """The name of the variable the key comes from, the first one set; AIHAWK_API_KEY when none is."""
        return next((name for name in KEY_ENVS if os.environ.get(name, "").strip()), KEY_ENV)

    def save_key(self, key: str) -> None:
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.key_file.touch(mode=0o600, exist_ok=True)
        self.key_file.write_text(key.strip(), encoding="utf-8")


def dry_run() -> bool:
    """Whether this run is a trial that sends nothing."""
    return bool(os.environ.get(DRY_RUN_ENV, "").strip())


def default_home() -> Path:
    return Path.home() / ".aihawk"


def _words(value: object, name: str) -> tuple[str, ...]:
    if value is None:
        return ()
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ConfigError(f"{name} must be a list of words")
    return tuple(value)


def _items(value: object, name: str) -> list[Any]:
    if value is None:
        return []
    if not isinstance(value, list):
        raise ConfigError(f"{name} must be a list")
    return value


def _days(value: object, name: str) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        raise ConfigError(f"{name} must be a whole number of days, not {value!r}") from None


def _text(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{name} must be a word or phrase, not {value!r}")
    return value


def _weight(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
        raise ConfigError(f"{name} must be a number, 0 or more, not {value!r}")
    return float(value)


def _node(entry: object) -> Node:
    if not isinstance(entry, dict):
        raise ConfigError(f"a node needs id, weight and forms: {entry!r}")
    forms = tuple(_form(item) for item in _items(entry.get("forms"), "a node's forms"))
    return Node(_text(entry.get("id"), "a node's id"), _weight(entry.get("weight", 1.0), "a node's weight"), forms)


def _form(entry: object) -> Form:
    if not isinstance(entry, dict):
        raise ConfigError(f"a form needs text and weight: {entry!r}")
    return Form(_text(entry.get("text"), "a form's text"), _weight(entry.get("weight", 1.0), "a form's weight"))


def _arc(entry: object) -> Arc:
    if not isinstance(entry, dict):
        raise ConfigError(f"an arc needs when or unless, and then: {entry!r}")
    when = str(entry.get("when") or "")
    unless = str(entry.get("unless") or "")
    # Exactly one condition: an arc with both, or with neither, would not say what it means.
    if bool(when) == bool(unless):
        raise ConfigError(f"an arc needs exactly one of when or unless: {entry!r}")
    then = tuple(_target(item) for item in _items(entry.get("then"), "an arc's then"))
    return Arc(then, when, unless)


def _target(entry: object) -> tuple[str, float]:
    if not isinstance(entry, dict):
        raise ConfigError(f"a target needs target and multiplier: {entry!r}")
    multiplier = entry.get("multiplier")
    if isinstance(multiplier, bool) or not isinstance(multiplier, (int, float)):
        raise ConfigError(f"a multiplier must be a number, not {multiplier!r}")
    return _text(entry.get("target"), "a target"), float(multiplier)


def _plan(value: object) -> Plan:
    if value is None:
        return Plan()
    if not isinstance(value, dict):
        raise ConfigError("filters.plan must be a mapping with nodes and arcs")
    nodes = tuple(_node(entry) for entry in _items(value.get("nodes"), "filters.plan.nodes"))
    arcs = tuple(_arc(entry) for entry in _items(value.get("arcs"), "filters.plan.arcs"))
    ids = {node.id for node in nodes}
    for arc in arcs:
        for target, _ in arc.then:
            if target != "*" and target not in ids:
                raise ConfigError(f"an arc targets {target!r}, which is no node in filters.plan")
    return Plan(nodes, arcs)


def load_config(workspace: Path) -> Config:
    """The settings in the folder. Nothing there yet is a new search, not an error."""
    path = workspace / CONFIG_FILE
    if not path.is_file():
        return Config(workspace=workspace)
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8-sig")) or {}
    except yaml.YAMLError as error:
        raise ConfigError(f"{path} is not valid YAML: {error}") from error
    if not isinstance(raw, dict):
        raise ConfigError(f"{path} must be a mapping of settings")

    filters = raw.get("filters") or {}
    if not isinstance(filters, dict):
        raise ConfigError("filters must be a mapping with include, exclude, locations, cities, countries and plan")
    return Config(
        workspace=workspace,
        goals=str(raw.get("goals") or ""),
        database=DEFAULT_DATABASE if str(raw.get("database") or OLD_DATABASE) == OLD_DATABASE else str(raw["database"]),
        max_age_days=_days(raw.get("max_age_days", DEFAULT_MAX_AGE_DAYS), "max_age_days"),
        model=str(raw.get("model") or DEFAULT_MODEL),
        quick_model=str(raw.get("quick_model") or DEFAULT_QUICK_MODEL),
        decision_model=str(raw.get("decision_model") or DEFAULT_DECISION_MODEL),
        base_url=str(raw.get("base_url") or DEFAULT_BASE_URL),
        filters=Filters(
            _words(filters.get("include"), "filters.include"),
            _words(filters.get("exclude"), "filters.exclude"),
            _words(filters.get("locations"), "filters.locations"),
            _words(filters.get("cities"), "filters.cities"),
            _words(filters.get("countries"), "filters.countries"),
            _plan(filters.get("plan")),
            _words(filters["exclude_sites"], "filters.exclude_sites") if "exclude_sites" in filters else DEFAULT_EXCLUDE_SITES,
        ),
    )


def elsewhere(client: object) -> bool:
    """Whether a client's address is known and is not OrcaRouter's: there OrcaRouter's own endpoints do not exist."""
    base_url = getattr(client, "base_url", None)
    return base_url is not None and not on_orcarouter(base_url)


def on_orcarouter(base_url: object) -> bool:
    """Whether an address is OrcaRouter's, where its own endpoints (Jev, the balance page, the charge records) exist."""
    return urlsplit(str(base_url)).hostname == urlsplit(ORCAROUTER_BASE_URL).hostname
