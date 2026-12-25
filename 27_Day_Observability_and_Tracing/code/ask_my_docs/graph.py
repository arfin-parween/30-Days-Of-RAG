"""A knowledge graph next to the vector index: GraphRAG, the small version (Day 23).

Chunks answer questions whose answer sits in one place. Some questions need two facts
from two places ("Who do I tell if I bring my dog to the Lisbon office?": the dog rule
is in the handbook, the Lisbon office manager is in the office directory), and some
need every fact of one kind ("Which tools does Zentrova use?"). A knowledge graph
stores facts as (subject, relation, object) triples, each linked to the section it
came from, so you can follow connections and collect facts across documents.

    KnowledgeGraph.load()      data/graph/zentrova_graph.json: entities and triples, written by hand
    validate(documents)        every triple's subject and object must appear in its section
    link(question)             which entities a question mentions (names and aliases)
    related_sections()         local search: sections reached from those entities in 1-2 hops
    global_facts()             global search: every fact of one type, or about one entity
    path(a, b)                 the chain of facts that connects two entities
    communities()              groups of closely connected entities (label propagation)
    extract_with_llm()         what an LLM extracts from one section (--llm), grounded and cached
    GraphStore                 any Ask My Docs index + the graph: the same search() interface
"""

import hashlib
import json
import re
from collections import Counter, defaultdict, deque
from dataclasses import dataclass

from pydantic import BaseModel

from . import config
from .chunkers import CHUNKERS, Chunk

GRAPH_FILE = config.DATA_DIR / "graph" / "zentrova_graph.json"
EXTRACTION_CACHE = config.CACHE_DIR / "graph_extraction"
GRAPH_SOURCE = "knowledge graph"  # the "source" of a chunk made of graph facts

# Global questions ask for every fact of one type, or everything about one entity.
# A simple pattern match: an LLM router could make this decision instead (Day 24).
TYPE_WORDS = {"Tool": ("tools", "apps", "systems"), "Person": ("people", "persons", "names"),
              "Course": ("courses", "trainings"), "Team": ("teams",)}
LIST_QUESTION = re.compile(r"^\s*(which|list|what are|name)\b", re.I)
ABOUT_QUESTION = re.compile(r"\b(say about|says about|responsible for|everything about|all about)\b", re.I)


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace("’", "'")).strip().lower()


@dataclass(frozen=True)
class Triple:
    subject: str
    relation: str
    object: str
    source: str
    section: str

    def text(self) -> str:
        return f"{self.subject} {self.relation} {self.object}"

    def label(self) -> str:
        return f"{self.source} › {self.section}"


class KnowledgeGraph:
    def __init__(self, entities: dict[str, dict], triples: list[Triple]):
        self.entities, self.triples = entities, triples
        self.touching = defaultdict(list)  # entity -> triples it's the subject or object of
        for t in triples:
            for end in (t.subject, t.object):
                if end in entities:
                    self.touching[end].append(t)
        names = [(alias, name) for name, e in entities.items() for alias in [name, *e.get("aliases", [])]]
        self._aliases = sorted(names, key=lambda pair: -len(pair[0]))  # longest first: "Data Privacy..." before "Data"

    @classmethod
    def load(cls, path=GRAPH_FILE) -> "KnowledgeGraph":
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls(data["entities"], [Triple(*t) for t in data["triples"]])

    # ------------------------------------------------------------ checking

    def validate(self, documents) -> list[str]:
        """Every triple's section must exist, and its subject and object must appear in it."""
        sections = section_chunks(documents)
        problems = []
        for t in self.triples:
            chunk = sections.get((t.source, t.section))
            if chunk is None:
                problems.append(f"no section {t.label()}: {t.text()}")
                continue
            text = _norm(chunk.text)
            for end in (t.subject, t.object):
                forms = [end, *self.entities.get(end, {}).get("aliases", [])]
                if not any(_norm(f) in text for f in forms):
                    problems.append(f'"{end}" is not in {t.label()}: {t.text()}')
        return problems

    # ------------------------------------------------------------ reading a question

    def link(self, text: str) -> list[str]:
        """Entities mentioned in a text, by name or alias, longest match first."""
        found, taken = [], []
        for alias, name in self._aliases:
            for m in re.finditer(rf"(?<!\w){re.escape(alias)}(?!\w)", text, re.I):
                if not any(a < m.end() and m.start() < b for a, b in taken):
                    taken.append((m.start(), m.end()))
                    if name not in found:
                        found.append(name)
        return found

    def neighbors(self, entity: str) -> list[str]:
        out = []
        for t in self.touching[entity]:
            other = t.object if t.subject == entity else t.subject
            if other in self.entities and other not in out:
                out.append(other)
        return out

    def related_sections(self, question: str, limit: int = 3, exclude=()) -> list[tuple[str, str, float, list[str]]]:
        """Local search: sections reached from the question's entities.

        Every entity the question mentions votes for the sections its facts come from
        (weight 2), and so does every neighbour of it, one hop further (weight 1). A vote
        is split over the sections the entity appears in, so a hub like Lisbon, with
        facts in 8 sections, gives each of them 2/8 and a rare entity like "dogs" gives
        its one section 2: the same idea as IDF in BM25 (Day 9). Returns
        (source, section, score, entities that led there), best first.
        """
        scores, via = Counter(), defaultdict(list)
        for seed in self.link(question):
            for weight, entities in ((2, [seed]), (1, self.neighbors(seed))):
                for entity in entities:
                    keys = dict.fromkeys((t.source, t.section) for t in self.touching[entity])  # ordered: ties stay put
                    for key in keys:
                        if entity not in via[key]:
                            scores[key] += weight / len(keys)
                            via[key].append(entity)
        ranked = [k for k, _ in scores.most_common() if k not in set(exclude)]
        return [(source, section, scores[(source, section)], via[(source, section)])
                for source, section in ranked[:limit]]

    def global_facts(self, question: str) -> tuple[str, list[Triple]] | None:
        """Global search: every fact about one type ("Which tools...?") or one entity ("...about Lisbon?")."""
        if LIST_QUESTION.search(question):
            for type_, words in TYPE_WORDS.items():
                if any(re.search(rf"\b{w}\b", question, re.I) for w in words):
                    members = [n for n, e in self.entities.items() if e["type"] == type_]
                    facts = [t for t in self.triples if t.subject in members or t.object in members]
                    return f"every {type_.lower()}", facts
        if ABOUT_QUESTION.search(question):
            linked = self.link(question)
            if linked:
                return f"everything about {linked[0]}", list(self.touching[linked[0]])
        return None

    def path(self, start: str, goal: str) -> list[Triple]:
        """The shortest chain of facts from one entity to another (breadth-first search)."""
        previous, queue = {start: None}, deque([start])
        while queue:
            node = queue.popleft()
            if node == goal:
                break
            for t in self.touching[node]:
                other = t.object if t.subject == node else t.subject
                if other in self.entities and other not in previous:
                    previous[other] = (node, t)
                    queue.append(other)
        if goal not in previous:
            return []
        chain, node = [], goal
        while previous[node]:
            node, t = previous[node]
            chain.append(t)
        return chain[::-1]

    def communities(self, rounds: int = 10) -> list[list[str]]:
        """Groups of entities more connected to each other than to the rest (label propagation).

        Microsoft's GraphRAG finds communities like these (with the Leiden algorithm)
        and has an LLM summarize each one, to answer "what is this corpus about?".
        """
        label = {e: e for e in self.touching}
        for _ in range(rounds):
            changed = False
            for entity in sorted(label):
                counts = Counter(label[n] for n in self.neighbors(entity))
                if counts:
                    best = max(sorted(counts), key=counts.__getitem__)
                    if best != label[entity]:
                        label[entity], changed = best, True
            if not changed:
                break
        groups = defaultdict(list)
        for entity, group in label.items():
            groups[group].append(entity)
        return sorted((sorted(g) for g in groups.values()), key=len, reverse=True)


# ------------------------------------------------------------------ text from the documents


def section_chunks(documents) -> dict[tuple[str, str], Chunk]:
    return {(c.source, c.title): c for doc in documents for c in CHUNKERS["sections"](doc)}


def facts_chunk(title: str, facts: list[Triple]) -> Chunk:
    """Graph facts as one chunk, each with the section it came from, so it can be cited and checked."""
    lines = [f"- {t.text()} ({t.label()})" for t in facts]
    return Chunk(GRAPH_SOURCE, title, "\n".join(lines))


class GraphStore:
    """An Ask My Docs index plus the knowledge graph, behind the same search() interface.

    - global questions get one extra chunk: the graph facts they ask for
    - other questions get up to `extra` more sections, reached through the graph
      from the entities they mention, after the index's own results
    """

    def __init__(self, base, graph: KnowledgeGraph, documents, extra: int = 2):
        self.base, self.graph, self.extra = base, graph, extra
        self.sections = section_chunks(documents)
        self.explain: list[list[dict]] = []

    @property
    def mode(self) -> str:
        return f"{getattr(self.base, 'mode', 'vector')} + graph"

    def sync(self, documents, quiet: bool = False):
        self.sections = section_chunks(documents)
        return self.base.sync(documents, quiet)

    def search(self, question: str, k: int = config.TOP_K, where: dict | None = None):
        hits = list(self.base.search(question, k, where=where))
        infos = list((getattr(self.base, "explain", None) or [[{}] * len(hits)])[0])
        infos += [{}] * (len(hits) - len(infos))
        wanted = self.graph.global_facts(question)
        if wanted:
            title, facts = wanted
            hits.append((facts_chunk(title, facts), 0.0))
            infos.append({"graph": f"{len(facts)} facts: {title}"})
        else:
            have = [(c.source, c.title) for c, _ in hits]
            for source, section, score, via in self.graph.related_sections(question, self.extra, exclude=have):
                if (source, section) in self.sections:
                    hits.append((self.sections[(source, section)], 0.0))
                    infos.append({"graph": "via " + ", ".join(via[:3])})
        self.explain = [infos]
        return hits

    def search_many(self, questions: list[str], k: int = config.TOP_K, where: dict | None = None):
        results, explain = [], []
        for q in questions:
            results.append(self.search(q, k, where))
            explain += self.explain
        self.explain = explain
        return results


# ------------------------------------------------------------------ the eval set


GRAPH_QUESTIONS = config.EVAL_DIR / "graph_questions.jsonl"


def load_graph_questions(documents, path=GRAPH_QUESTIONS) -> list[dict]:
    """The Day 23 questions, each with "wanted": what its context must contain.

    multi-hop: the 2 sections the answer needs. global: every item ("items"), or every
    section that mentions a term ("mentions": found by a string search, not by hand).
    """
    sections = section_chunks(documents)
    questions = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    for q in questions:
        if "needs" in q:
            q["wanted"] = [f"{source} › {section}" for source, section in q["needs"]]
        elif "items" in q:
            q["wanted"] = q["items"]
        else:
            term = _norm(q["mentions"])
            q["wanted"] = [f"{source} › {section}" for (source, section), c in sections.items()
                           if term in _norm(c.text)]
    return questions


def found(question: dict, hits) -> list[str]:
    """Which of a question's wanted things are in the retrieved context.

    A section counts if it was retrieved, or if a graph fact from it is in the context
    (the facts chunk cites the section of every fact). An item counts if its name is.
    """
    labels = {f"{c.source} › {c.title}" for c, _ in hits}
    text = _norm(" ".join(c.text for c, _ in hits))
    if "items" in question:
        return [item for item in question["wanted"] if _norm(item) in text]
    return [w for w in question["wanted"] if w in labels or _norm(f"({w})") in text]


# ------------------------------------------------------------------ extraction with an LLM


EXTRACT_PROMPT = """You build a knowledge graph from company documents.
From the section below, extract every fact as a triple: subject, relation, object.

Rules:
1. Subjects and objects are short names copied from the text: people, places, teams, tools,
   courses, policies, numbers with their units ("190 euros per night").
2. The relation is a short verb phrase: "is the office manager of", "is taught in", "costs".
3. One fact per triple. Split "X costs 950 euros and is taught in Lisbon" into two.
4. Only facts stated in the section. Nothing from general knowledge."""


class ExtractedTriple(BaseModel):
    subject: str
    relation: str
    object: str


class Extraction(BaseModel):
    triples: list[ExtractedTriple]


def extract_with_llm(chunk: Chunk) -> list[Triple]:
    """Triples your LLM finds in one section, keeping only those whose ends appear in it. Cached."""
    from .structured import ask_structured

    EXTRACTION_CACHE.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256((config.LLM_MODEL + EXTRACT_PROMPT + chunk.text).encode("utf-8")).hexdigest()[:16]
    path = EXTRACTION_CACHE / f"{key}.json"
    if path.exists():
        rows = json.loads(path.read_text(encoding="utf-8"))
    else:
        result = ask_structured(f"Section: {chunk.label()}\n\n{chunk.text}", Extraction, system=EXTRACT_PROMPT)
        rows = [t.model_dump() for t in result.value.triples] if result.value else []
        path.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    text = _norm(chunk.text)
    return [Triple(r["subject"], r["relation"], r["object"], chunk.source, chunk.title) for r in rows
            if _norm(r["subject"]) in text and _norm(r["object"]) in text]
