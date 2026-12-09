"""Hugging Face Space entry point for Checkpoint 50.

Runs the demo exactly as server.py does locally (same model, same page, same API), but listens on 0.0.0.0
so the Space can reach it. server.py itself only listens on 127.0.0.1 and is left unchanged.
"""
import os
from http.server import ThreadingHTTPServer

import server  # importing it loads the model, as when server.py runs locally

if __name__ == "__main__":
    server.run(["warm up"])
    port = int(os.environ.get("PORT", 7860))
    print(f"Checkpoint 50 is listening on port {port}", flush=True)
    ThreadingHTTPServer(("0.0.0.0", port), server.Handler).serve_forever()
