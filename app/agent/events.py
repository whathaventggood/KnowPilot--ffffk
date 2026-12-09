"""按 Run 隔离的 Agent 执行事件通道。

模型与工具在同步工作线程中执行，SSE 端点在事件循环中消费事件。发布者只会在
锁内为单个 Run 追加事件，再通过 ``call_soon_threadsafe`` 投递到订阅队列；因此
不同 Run 的事件不会串线，慢客户端也不会阻塞 Agent。

事件按 Run 保留一段时间。SSE 重新连接时先回放已发布事件，再接收实时事件；
即使连接发生在 Run 开始之后，也不会丢失文本增量。Run 结束后通道关闭但保留
回放窗口，随后由容量上限淘汰最旧的已关闭通道。
"""

from __future__ import annotations

import asyncio
from collections import OrderedDict
from dataclasses import dataclass, field
from threading import Lock
from time import monotonic
from typing import Any

TERMINAL_EVENT = "done"
CLOSED_RETENTION_SECONDS = 300.0
MAX_RETAINED_RUNS = 256


@dataclass(frozen=True)
class RunEvent:
    id: int
    type: str
    data: Any


@dataclass
class _Subscriber:
    loop: asyncio.AbstractEventLoop
    queue: asyncio.Queue[RunEvent | None]


@dataclass
class _RunChannel:
    next_id: int = 0
    events: list[RunEvent] = field(default_factory=list)
    subscribers: list[_Subscriber] = field(default_factory=list)
    closed: bool = False
    closed_at: float | None = None


class RunEventBroker:
    """线程安全的 Run 事件总线。"""

    def __init__(self, *, retention_seconds: float = CLOSED_RETENTION_SECONDS):
        self._lock = Lock()
        self._channels: OrderedDict[int, _RunChannel] = OrderedDict()
        self._retention_seconds = retention_seconds

    def publish(self, run_id: int, event_type: str, data: Any) -> RunEvent | None:
        # 同一 Run 的事件序号单调递增，供 SSE Last-Event-ID 断线续传去重。
        with self._lock:
            channel = self._channel(run_id)
            if channel.closed:
                return None
            channel.next_id += 1
            event = RunEvent(channel.next_id, event_type, data)
            channel.events.append(event)
            for subscriber in tuple(channel.subscribers):
                self._deliver(subscriber, event)
            if event_type == TERMINAL_EVENT:
                self._close_channel(channel)
            return event

    def subscribe(
        self, run_id: int, loop: asyncio.AbstractEventLoop, after: int = 0
    ) -> "RunSubscription":
        # 锁内完成“回放 + 注册订阅”，避免回放与实时发布之间出现空档。
        queue: asyncio.Queue[RunEvent | None] = asyncio.Queue()
        with self._lock:
            channel = self._channel(run_id)
            for event in channel.events:
                if event.id > after:
                    queue.put_nowait(event)
            if channel.closed:
                queue.put_nowait(None)
            else:
                channel.subscribers.append(_Subscriber(loop, queue))
        return RunSubscription(self, run_id, queue)

    def close(self, run_id: int) -> None:
        with self._lock:
            channel = self._channels.get(run_id)
            if channel is not None and not channel.closed:
                self._close_channel(channel)

    def has_events(self, run_id: int) -> bool:
        with self._lock:
            channel = self._channels.get(run_id)
            return channel is not None and bool(channel.events)

    def _channel(self, run_id: int) -> _RunChannel:
        channel = self._channels.get(run_id)
        if channel is None:
            channel = _RunChannel()
            self._channels[run_id] = channel
            self._channels.move_to_end(run_id)
        else:
            self._channels.move_to_end(run_id)
        if len(self._channels) > MAX_RETAINED_RUNS:
            self._evict_locked()
        return channel

    def _close_channel(self, channel: _RunChannel) -> None:
        channel.closed = True
        channel.closed_at = monotonic()
        # 终态事件已经入队；结束后再投递哨兵，SSE 读取完即可退出。
        for subscriber in tuple(channel.subscribers):
            self._deliver(subscriber, None)
        channel.subscribers.clear()

    @staticmethod
    def _deliver(subscriber: _Subscriber, event: RunEvent | None) -> None:
        def put() -> None:
            try:
                subscriber.queue.put_nowait(event)
            except RuntimeError:
                # 事件循环已关闭，订阅者随后会自行清理。
                pass

        try:
            subscriber.loop.call_soon_threadsafe(put)
        except RuntimeError:
            pass

    def _evict_locked(self) -> None:
        now = monotonic()
        for run_id, channel in list(self._channels.items()):
            if len(self._channels) <= MAX_RETAINED_RUNS:
                return
            expired = (
                channel.closed
                and channel.closed_at is not None
                and now - channel.closed_at > self._retention_seconds
            )
            if expired or (channel.closed and not channel.subscribers):
                self._channels.pop(run_id, None)


class RunSubscription:
    def __init__(self, broker: RunEventBroker, run_id: int, queue: asyncio.Queue[RunEvent | None]):
        self.broker = broker
        self.run_id = run_id
        self.queue = queue

    async def get(self, timeout: float) -> RunEvent | None:
        return await asyncio.wait_for(self.queue.get(), timeout)

    def close(self) -> None:
        with self.broker._lock:
            channel = self.broker._channels.get(self.run_id)
            if channel is None:
                return
            channel.subscribers = [
                subscriber
                for subscriber in channel.subscribers
                if subscriber.queue is not self.queue
            ]


class NullRunEvents:
    """测试或离线场景使用的空通道，保持 Agent 调用路径一致。"""

    def publish(self, run_id: int, event_type: str, data: Any) -> None:
        return None
