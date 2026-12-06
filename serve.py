"""WebSocket entry point. The kit connects here and hands each task to the loop."""

import taskbridge as tb
from harness import solve


def main() -> None:
    # Listens on 0.0.0.0:$PORT. solve(session) runs one task and returns the summary.
    tb.run(solve)


if __name__ == "__main__":
    main()
