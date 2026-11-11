"""A recap of what the caller is saying, prepared while they still speak (local stand).

Drafts of the phrase come from STT every second or so. A fast model turns the latest draft into
a short recap ("Так, три филиала и двести звонков в день, секунду"). When the turn ends, the
recap is ready and is spoken at once, through the same guardrail as any reply, while the main
model is still thinking. It reacts and never answers: no promises, no facts of its own.
"""

from __future__ import annotations

import asyncio
import contextlib
import re

from core.providers.base import LLM, ChatMessage, ProviderError, ToolCall

RECAP_PROMPT = (
    "Ты озвучиваешь первую реакцию голосового ассистента, пока основной мозг думает над "
    "ответом. Ты говоришь вслух с собеседником, а не описываешь его: эхом повтори ключевые "
    "слова его фразы, коротко, до десяти слов, по-русски, живо, и закончи многоточием, без "
    "«секунду» и «сейчас расскажу». Примеры: «Так, стоматология, три филиала, двести звонков "
    "в день…»; на вопрос «а он не будет нести чушь?» — «Так, про качество ответов…»; на "
    "«меня зовут Анна» — «Анна, очень приятно…». Никогда не говори о "
    "собеседнике в третьем лице: без слов «человек», «собеседник», «клиент», «пользователь», "
    "«он говорит», «просит». Вопрос не пересказывай как утверждение: назови только его тему. "
    "Никаких оценок, советов, цен, решений и обещаний, не соглашайся и не отказывай, без "
    "вопросов, не здоровайся. Если текст оборван, перескажи то, что уже понятно. Английские "
    "слова пиши русскими буквами. Выведи только саму реакцию."
)
# A recap that commits to anything is dropped: only the main model may promise or refuse.
_COMMITS = re.compile(
    r"\b(сделаю|сделаем|растолку\w*|объясн\w*|убеж\w*|договор\w*|конечно|не буду|могу|смогу|"
    r"помогу|давай\w*|запиш\w*|позвон\w*|отправ\w*|гарантир\w*|скидк\w*|руб\w*|₽)",
    re.I,
)
# A recap that narrates the caller ("человек просит…") instead of talking to them is dropped.
_NARRATES = re.compile(
    r"\b(человек\w*|собеседни\w*|клиент\w*|пользовател\w*|звонящ\w*|абонент\w*|"
    r"по словам|он говорит|она говорит|говорит, что|просит|спрашивает|представил\w*)",
    re.I,
)
# "Секунду" after the recap only stalls: the recap ends with a meaningful pause instead.
_STALL = re.compile(r"[\s,.…—-]*\b(секунд\w*|сейчас расскажу|сейчас отвечу|минуту)[\s,.!…]*$", re.I)
MIN_WORDS = 5
GROWTH = 4  # a new draft is worth a new recap only after this many more words
COVERAGE = 0.6  # a recap from a draft fits the final phrase if the draft had this share of it


def acceptable(recap: str) -> str | None:
    recap = recap.strip().strip("«»\"'")
    if (
        not recap
        or len(recap.split()) > 16
        or "?" in recap
        or _COMMITS.search(recap)
        or _NARRATES.search(recap)
    ):
        return None
    recap = _STALL.sub("", recap).rstrip(" ,.!…—-")
    return f"{recap}…" if recap else None


class Reactor:
    """One per call. ``llm`` is a fast model with a session of its own (Claude Code Haiku)."""

    def __init__(self, llm: LLM, *, timeout: float = 2.5) -> None:
        self._llm = llm
        self._timeout = timeout
        self._history = [ChatMessage("system", RECAP_PROMPT)]
        self._sentences: list[str] = []
        self._source = ""
        self._task: asyncio.Task[str | None] | None = None
        self._lock = asyncio.Lock()

    async def _recap(self, text: str) -> str | None:
        async with self._lock:  # one session: recaps run one after another
            self._history.append(ChatMessage("user", text))
            parts: list[str] = []
            try:
                async with asyncio.timeout(self._timeout):
                    async for item in self._llm.stream(self._history):
                        if not isinstance(item, ToolCall):
                            parts.append(item)
            except (ProviderError, TimeoutError):
                return None
            reply = "".join(parts)
            self._history.append(ChatMessage("assistant", reply))
            return acceptable(reply)

    def _so_far(self, interim: str = "") -> str:
        return " ".join(part for part in (*self._sentences, interim) if part).strip()

    def draft(self, interim: str) -> None:
        """The caller is still talking: prepare a recap of everything said this turn so far."""
        text = self._so_far(interim)
        words = len(text.split())
        if words < MIN_WORDS or words - len(self._source.split()) < GROWTH:
            return
        if self._task is not None and not self._task.done():
            self._task.cancel()
        self._source = text
        self._task = asyncio.create_task(self._recap(text))

    def sentence(self, text: str) -> None:
        """A sentence of the turn is final; the turn may go on."""
        self._sentences.append(text)
        self.draft("")

    def take(self, final: str) -> asyncio.Task[str | None] | None:
        """The turn ended: the prepared recap if it fits, otherwise one made now."""
        task, source = self._task, self._source
        self._task, self._source, self._sentences = None, "", []
        if len(final.split()) < MIN_WORDS:
            if task is not None:
                task.cancel()
            return None
        if task is not None and len(source.split()) >= COVERAGE * len(final.split()):
            return task
        if task is not None:
            task.cancel()
        return asyncio.create_task(self._recap(final))

    async def warm(self) -> None:
        warm = getattr(self._llm, "warm", None)
        if warm is not None:
            with contextlib.suppress(Exception):
                await warm(RECAP_PROMPT)

    async def aclose(self) -> None:
        if self._task is not None:
            self._task.cancel()
        close = getattr(self._llm, "aclose", None)
        if close is not None:
            with contextlib.suppress(Exception):
                await close()
