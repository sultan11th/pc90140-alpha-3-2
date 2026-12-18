# AI trajectory

`session.jsonl` is the Claude Code session (Claude Opus 5.5, effort xhigh) that found and verified the result,
from its first message, one JSON record per event with the original UTC timestamp. Records:
user messages, the assistant's visible messages, every tool call (tool name and full input), every tool result,
and the summary written when the session's context was compacted once.

How it was made: `src/export_trajectory.py` (in this repository) reads the raw session file and

- keeps only the records above. It drops the client's metadata records (account and organisation ids,
  credentials, API request records, bridge sessions, classifier data, file-history snapshots) and the model's
  hidden reasoning blocks.
- replaces e-mail addresses, access tokens and keys (none were found), session links and session ids by placeholders.
- removes lines about an unrelated job that shared the compute machine. It also removes the tool calls that
  touched private data (for example the redaction itself), together with their results. Each removal leaves a
  placeholder, so the sequence of events stays complete.
- checks the output against a private term list and against all dropped id values, and fails if any is found.

Nothing else was edited.
