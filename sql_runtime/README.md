# sql_runtime: the SQL agent, APICookbook fork of decode

A zero-shot text-to-SQL agent. A user asks a business question; the agent answers with one
verified read-only PostgreSQL SELECT. It is a trimmed copy of `agent_runtime/`, which is a fork of
[decode](https://github.com/decodingai-magazine/building-a-coding-agent-from-scratch-course)
(Apache-2.0). The Python package keeps the name `decode`.

Plan and decisions: [../docs/sql-agent-plan.md](../docs/sql-agent-plan.md) and
[docs/adr/0025-sql-agent-fork.md](docs/adr/0025-sql-agent-fork.md). Every change: [NOTICE](NOTICE).

```bash
uv sync                          # Python 3.12
uv run pytest tests/unit         # the unit tests
uv run decode run "<question>"   # one headless run (needs ANTHROPIC_API_KEY)
uv run python -m decode.runner   # the HTTP runner, port 7800 (needs RUNNER_TOKEN)
```
