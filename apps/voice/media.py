"""Pipecat serializer over the abstract media protocol, and the telephony transport."""

from __future__ import annotations

from typing import Any

from fastapi import WebSocket
from pipecat.frames.frames import (
    Frame,
    InputAudioRawFrame,
    InterruptionFrame,
    OutputAudioRawFrame,
)
from pipecat.serializers.base_serializer import FrameSerializer
from pipecat.transports.websocket.fastapi import FastAPIWebsocketParams, FastAPIWebsocketTransport

from core.providers.media import MediaEventKind, MediaProtocol


class TelephonyFrameSerializer(FrameSerializer):
    """Maps call audio to the provider's messages. A real adapter is one MediaProtocol."""

    def __init__(self, protocol: MediaProtocol, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._protocol = protocol
        # The caller hung up in an orderly way; an abrupt close leaves this False.
        self.stopped = False

    async def serialize(self, frame: Frame) -> str | bytes | None:
        if isinstance(frame, OutputAudioRawFrame):
            return self._protocol.encode_audio(frame.audio)
        if isinstance(frame, InterruptionFrame):
            return self._protocol.encode_clear()
        return None

    async def deserialize(self, data: str | bytes) -> Frame | None:
        event = self._protocol.decode(data)
        if event is None:
            return None
        if event.kind is MediaEventKind.AUDIO:
            return InputAudioRawFrame(
                audio=event.audio, sample_rate=self._protocol.sample_rate, num_channels=1
            )
        self.stopped = True
        return None


def build_media_transport(
    websocket: WebSocket, serializer: TelephonyFrameSerializer, sample_rate: int
) -> FastAPIWebsocketTransport:
    return FastAPIWebsocketTransport(
        websocket,
        FastAPIWebsocketParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
            audio_in_sample_rate=sample_rate,
            audio_out_sample_rate=sample_rate,
            add_wav_header=False,
            serializer=serializer,
        ),
    )
