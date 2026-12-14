"""One command to run everything:  python start.py
Builds the dataset + models on first run (~1-2 min), then starts the dashboard at http://localhost:8000"""
import threading
import time
import webbrowser

import uvicorn

from src.config import DB_PATH


def main():
    if not DB_PATH.exists():
        print("First run: building dataset, NLP features, models and database ...")
        import run_pipeline
        run_pipeline.main()
    threading.Thread(target=lambda: (time.sleep(2), webbrowser.open("http://localhost:8000")), daemon=True).start()
    uvicorn.run("backend.main:app", host="127.0.0.1", port=8000)


if __name__ == "__main__":
    main()
