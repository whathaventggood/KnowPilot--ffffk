from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from threading import RLock

from sqlalchemy.orm import Session, sessionmaker

from app.agent.graph import Agent
from app.config import Settings
from app.services.knowledge import KnowledgeService


@dataclass(frozen=True)
class Runtime:
    sessions: sessionmaker[Session]
    knowledge: KnowledgeService
    agent: Agent


@dataclass
class RuntimeVersion:
    runtime: Runtime
    resources: ExitStack
    requests: int = 0
    retired: bool = False


class RuntimePool:
    def __init__(self, build: Callable[[Settings, ExitStack], Runtime], settings: Settings):
        self.build = build
        self.lock = RLock()
        self.active = self._create(settings)

    def _create(self, settings: Settings) -> RuntimeVersion:
        with ExitStack() as resources:
            runtime = self.build(settings, resources)
            return RuntimeVersion(runtime, resources.pop_all())

    @contextmanager
    def use(self) -> Iterator[Runtime]:
        with self.lock:
            version = self.active
            version.requests += 1
        try:
            yield version.runtime
        finally:
            with self.lock:
                version.requests -= 1
                if version.retired and version.requests == 0:
                    version.resources.close()

    def replace(self, settings: Settings, persist: Callable[[Settings], None]) -> None:
        candidate = self._create(settings)
        try:
            persist(settings)
        except Exception:
            candidate.resources.close()
            raise
        with self.lock:
            old = self.active
            self.active = candidate
            old.retired = True
            if old.requests == 0:
                old.resources.close()

    def close(self) -> None:
        with self.lock:
            self.active.resources.close()
