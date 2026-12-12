"""One-command launcher for StockTrend: runs tests, starts server, opens browser."""

from __future__ import annotations

import argparse
import errno
import sys
import threading
import unittest
import webbrowser
from pathlib import Path

from src.server import create_server


def run_test_suite() -> bool:
    """Discover and execute all unit/integration tests before launching."""
    tests_dir = Path(__file__).resolve().parent / "tests"
    print("=== Step 1/2: Running StockTrend Automated Tests ===", flush=True)
    suite = unittest.defaultTestLoader.discover(start_dir=str(tests_dir), pattern="test_*.py")
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return result.wasSuccessful()


def main() -> None:
    """Run tests, start the StockTrend Python backend, and open the dashboard."""
    parser = argparse.ArgumentParser(
        description="Run StockTrend tests, start the backend server, and open the dashboard."
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Preferred TCP port (default: 8000)")
    parser.add_argument(
        "--skip-tests",
        action="store_true",
        help="Skip running the test suite before starting the server",
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Do not automatically open the web browser",
    )
    args = parser.parse_args()

    if not args.skip_tests:
        ok = run_test_suite()
        if not ok:
            print("\nTests failed. Server launch aborted.", file=sys.stderr, flush=True)
            sys.exit(1)
        print("\n=== All tests passed! Starting StockTrend Server ===", flush=True)

    server = None
    chosen_port = args.port
    for offset in range(10):
        candidate = args.port + offset
        try:
            server = create_server(host=args.host, port=candidate)
            chosen_port = candidate
            break
        except OSError as exc:
            if exc.errno in (errno.EADDRINUSE, 10048, 98) and offset < 9:
                if offset == 0:
                    print(
                        f"Port {candidate} is already in use; trying next available port...",
                        flush=True,
                    )
                continue
            raise

    assert server is not None
    url = f"http://{args.host}:{chosen_port}/"
    print(f"=== Step 2/2: StockTrend Dashboard ready at {url} ===", flush=True)
    print("Press Ctrl+C to stop the server.\n", flush=True)

    if not args.no_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down StockTrend server...", flush=True)
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
