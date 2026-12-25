"""Conversations: turn a follow-up message into something you can search for (Day 18).

"And in Paris?" means nothing to a retriever. Ways to fix that, cheapest first:

    last       search the message as typed (what Ask My Docs did until today)
    previous   the previous message + this one
    all        every message of the conversation so far
    heuristic  if the message looks like a follow-up, add the last message that started
               the topic; if it switches topic ("Different question: ..."), drop the history
    condense   an LLM rewrites the message as a standalone question, using the conversation

History is also shown to the LLM that writes the answer, so it can follow the
conversation, but only the last few turns (History.window), to keep the prompt small.
"""

import re
from dataclasses import dataclass, field

from .llm import ask_with_usage

STRATEGIES = ("last", "previous", "all", "heuristic", "condense")
MAX_QUERY_CHARS = 300

SWITCH = re.compile(
    r"^\s*(?:(?:thanks|thank you|ok|okay|great|sorry)\b[!.,]*\s*)*"
    r"(?:(?:a\s+|another\s+)?(?:different|new|other|unrelated)\s+(?:topic|question|thing)|change of topic|"
    r"something else)\s*[:,.!-]*\s*", re.I)
FOLLOW_UP_START = re.compile(r"^\s*(?:and|but|also|so|then|what about|how about|what if)\b", re.I)
REFERRING = {"it", "its", "they", "them", "their", "that", "those", "this", "these", "there", "one", "ones",
             "he", "she", "same", "instead", "then"}


@dataclass
class Turn:
    message: str     # what the user typed
    query: str       # what was searched for
    answer: str = ""


@dataclass
class History:
    turns: list[Turn] = field(default_factory=list)
    window: int = 3            # turns shown to the LLM
    answer_chars: int = 200    # each earlier answer is cut to this length

    def add(self, message: str, query: str, answer: str = "") -> None:
        self.turns.append(Turn(message, query, answer))

    def clear(self) -> None:
        self.turns.clear()

    def as_text(self, window: int | None = None, answer_chars: int | None = None) -> str:
        """The last turns as "User: ... / Assistant: ..." lines, for a prompt."""
        window = self.window if window is None else window
        limit = self.answer_chars if answer_chars is None else answer_chars
        lines = []
        for turn in self.turns[-window:] if window else self.turns:
            answer = turn.answer if len(turn.answer) <= limit else turn.answer[:limit].rstrip() + "…"
            lines += [f"User: {turn.message}", f"Assistant: {answer}"]
        return "\n".join(lines)


def strip_switch(message: str) -> tuple[bool, str]:
    """(True, "how do I reset my password?") for "Thanks! Different topic: how do I reset my password?"."""
    match = SWITCH.match(message)
    if not match:
        return False, message
    rest = message[match.end():].strip()
    return True, (rest[:1].upper() + rest[1:]) if rest else message


def looks_like_follow_up(message: str) -> bool:
    """A cheap guess: starts with "and/what about", refers back ("it", "that", "there"), or is very short."""
    words = re.findall(r"[a-z']+", message.lower())
    return bool(FOLLOW_UP_START.match(message)) or bool(REFERRING & set(words)) or len(words) <= 3


def heuristic_query(message: str, history: History) -> str:
    switched, rest = strip_switch(message)
    if switched or not history.turns or not looks_like_follow_up(message):
        return rest
    # the most recent message that started a topic (wasn't a follow-up itself)
    anchor = next((t.message for t in reversed(history.turns)
                   if strip_switch(t.message)[0] or not looks_like_follow_up(t.message)), history.turns[0].message)
    return f"{strip_switch(anchor)[1]} {message}"


CONDENSE_PROMPT = """You rewrite the user's latest message in a conversation as a standalone question for a search engine.
Rules:
- The question must make sense without the conversation: replace words like "it", "that", "there",
  "the same" or "instead" with what they refer to.
- Keep names, numbers and terms exactly as written.
- If the latest message is already a standalone question, or starts a new topic, return it unchanged,
  without phrases like "thanks" or "different topic".
- Do not answer the question. Do not add facts that aren't in the conversation.
Reply with the question only, on one line."""


def condense(message: str, history: History) -> str:
    """Ask the LLM for a standalone question; fall back to the heuristic if its reply isn't usable."""
    if not history.turns:
        return strip_switch(message)[1]
    prompt = f"<conversation>\n{history.as_text()}\n</conversation>\n\n<latest>\n{message}\n</latest>"
    reply, _ = ask_with_usage(prompt, system=CONDENSE_PROMPT)
    lines = [line for line in reply.strip().splitlines() if line.strip()]
    query = re.sub(r"^(standalone question|question|rewritten)\s*:\s*", "", lines[0].strip(), flags=re.I) if lines else ""
    query = query.strip().strip('"“”').strip()
    if not 3 <= len(query) <= MAX_QUERY_CHARS:
        return heuristic_query(message, history)
    return query


def search_query(message: str, history: History, strategy: str = "condense") -> str:
    """The text to search for, for this message in this conversation."""
    users = [t.message for t in history.turns]
    if strategy == "last":
        return message
    if strategy == "previous":
        return " ".join(users[-1:] + [message])
    if strategy == "all":
        return " ".join(users + [message])
    if strategy == "heuristic":
        return heuristic_query(message, history)
    if strategy == "condense":
        return condense(message, history)
    raise ValueError(f"unknown strategy {strategy!r}; choose from {', '.join(STRATEGIES)}")
