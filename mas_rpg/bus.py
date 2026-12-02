"""Шина сообщений (Message Bus) с полным логированием трасс и подсчётом метрик."""

from __future__ import annotations
from collections import Counter
from typing import Dict, List
from .models import Message, MessageType


class MessageBus:
    def __init__(self, network_latency: float = 0.02) -> None:
        self.network_latency = network_latency
        self._msg_counter = 0
        self.trace: List[Message] = []
        self.counts_by_type: Counter[MessageType] = Counter()
        self.overhead_count: int = 0

    def send(
        self,
        sender_id: str,
        receiver_id: str,
        msg_type: MessageType,
        payload: Dict,
        timestamp: float,
        is_overhead: bool = False,
    ) -> Message:
        self._msg_counter += 1
        msg = Message(
            msg_id=f"msg_{self._msg_counter:06d}",
            sender_id=sender_id,
            receiver_id=receiver_id,
            msg_type=msg_type,
            payload=payload,
            timestamp=round(timestamp, 4),
            is_overhead=is_overhead,
        )
        self.trace.append(msg)
        self.counts_by_type[msg_type] += 1
        if is_overhead:
            self.overhead_count += 1
        return msg

    @property
    def total_messages(self) -> int:
        return len(self.trace)
