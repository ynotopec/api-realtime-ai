# Remaining differences from the latest OpenAI Realtime protocol

The WebSocket bridge emits `response.output_item.added`, `response.output_text.delta` / `done`, `response.output_audio.delta` / `done`, a top-level `error` event on upstream failures, and completes each turn with `response.done` (including its `status` field). Event names were verified against the official reference on 2026-12-24.

The points below summarise what still diverges from the reference implementation documented at https://developers.openai.com/api/reference/resources/realtime/server-events.

| Area | Implementation here | Current OpenAI spec | Notes |
| --- | --- | --- | --- |
| Text streaming cadence | Entire reply emitted in a single `response.output_text.delta` | Token-sized deltas (`response.output_text.delta`) | Current behaviour is technically valid but differs from streaming-first examples. |
| Events not emitted | Item lifecycle limited to `response.output_item.added` | `response.content_part.added` / `.done`, `response.output_item.done`, `response.output_audio_transcript.delta` / `.done`, and `rate_limits.updated` are also emitted | Clients needing these events must synthesise them locally. |
| Extra events | Emits `response.cancelled` on cancellation | Cancellation is conveyed through `response.done` (`status: "cancelled"`) | Additive event; spec-only clients can ignore it. |
| Safety / moderation hooks | Not implemented (`response.warning`, refusal deltas, etc.) | Implemented in official API | Server never surfaces refusal or moderation metadata. |
| Parallel responses | One active `response_id` at a time | Multiple concurrent `response.create` per session | Requests beyond the first are ignored until the in-flight response completes. |

## Additional considerations

* **Input audio**: Clients must continue to send base64 PCM16 @ 24 kHz frames via `input_audio_buffer.append`. No support exists for the newer `input_audio_buffer.commit` payload metadata (`format`, `channels`, etc.).
* **Session configuration**: Fields recently added to `session.update` (tool choice policies, modalities per response, etc.) are not surfaced or stored.
* **Error surface**: The server emits a top-level `error` event when upstream services fail, matching the current spec. The official spec distinguishes between transport errors and moderation-specific warnings, which are not surfaced here.

For an exact reference, compare the events emitted by this bridge against the schema published at https://developers.openai.com/api/reference/resources/realtime/server-events (checked 2026-12-24). The previous pointer to `external-test/realtime/schema.json` was dropped: that file no longer exists in this repository.