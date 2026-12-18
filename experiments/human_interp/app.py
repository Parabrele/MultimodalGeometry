"""
app.py

Flask web app that presents the ViT-vs-DINO feature-alignment 2AFC task and
logs every response to a CSV file.

Usage:
    python app.py --data experiment_data --port 5000

Then open http://localhost:5000 (or your server's address) in a browser.
Each participant enters an ID, the app serves trials from experiment_data/trials.json
in randomized (per-participant) order, and appends one row per trial to
experiment_data/responses.csv.

To run for multiple simultaneous participants (e.g. deployed on a small server
for an online study), each participant gets a session cookie so trial order
and progress are tracked independently.
"""

import argparse
import csv
import json
import os, sys
from pathlib import Path
import random
import time
from datetime import datetime, timezone

from flask import Flask, jsonify, render_template, request, send_from_directory, session

app = Flask(__name__)
app.secret_key = os.environ.get("EXPERIMENT_SECRET_KEY", "dev-secret-change-me")

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repo root, on any machine
os.chdir(PROJECT_ROOT)
sys.path.insert(0, PROJECT_ROOT)

DATA_DIR = "experiment_data"
TRIALS = []
RESPONSES_PATH = ""
CSV_FIELDS = [
    "participant_id",
    "session_id",
    "trial_order",       # position shown to this participant (0-indexed)
    "trial_id",
    "condition",
    "group",
    "ref_model",
    "other_model",
    "feature_id",
    "foil_feature_id",
    "a_position",
    "response",           # "left" | "right"
    "chose_a",            # bool: did participant pick the position holding A
    "rt_ms",
    "server_timestamp_utc",
]


def load_trials():
    global TRIALS
    with open(os.path.join(DATA_DIR, "trials.json")) as f:
        TRIALS = json.load(f)


def ensure_csv():
    if not os.path.exists(RESPONSES_PATH):
        with open(RESPONSES_PATH, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
            writer.writeheader()


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/start", methods=["POST"])
def start():
    payload = request.get_json(force=True)
    participant_id = payload.get("participant_id", "").strip()
    if not participant_id:
        return jsonify({"error": "participant_id required"}), 400

    order = list(range(len(TRIALS)))
    random.Random(f"{participant_id}-{time.time()}").shuffle(order)

    session["participant_id"] = participant_id
    session["session_id"] = f"{participant_id}-{int(time.time())}"
    session["order"] = order
    session["cursor"] = 0

    return jsonify({"n_trials": len(order)})


@app.route("/api/next_trial")
def next_trial():
    order = session.get("order")
    cursor = session.get("cursor")
    if order is None:
        return jsonify({"error": "not started"}), 400
    if cursor >= len(order):
        return jsonify({"done": True})

    trial_idx = order[cursor]
    trial = TRIALS[trial_idx]

    # Do NOT reveal which side is "A" or "B" to the client beyond image order.
    left_images = trial["a_images"] if trial["a_position"] == "left" else trial["b_images"]
    right_images = trial["b_images"] if trial["a_position"] == "left" else trial["a_images"]

    return jsonify(
        {
            "done": False,
            "trial_order": cursor,
            "n_trials": len(order),
            "ref_images": trial["ref_images"],
            "left_images": left_images,
            "right_images": right_images,
            "trial_id": trial["trial_id"],
            "shown_at_ms": int(time.time() * 1000),
        }
    )


@app.route("/api/respond", methods=["POST"])
def respond():
    payload = request.get_json(force=True)
    order = session.get("order")
    cursor = session.get("cursor")
    participant_id = session.get("participant_id")
    session_id = session.get("session_id")

    if order is None or cursor is None or cursor >= len(order):
        return jsonify({"error": "no active trial"}), 400

    trial_idx = order[cursor]
    trial = TRIALS[trial_idx]

    response_side = payload.get("response")  # "left" | "right"
    rt_ms = payload.get("rt_ms")
    if response_side not in ("left", "right"):
        return jsonify({"error": "response must be 'left' or 'right'"}), 400

    chose_a = response_side == trial["a_position"]

    row = {
        "participant_id": participant_id,
        "session_id": session_id,
        "trial_order": cursor,
        "trial_id": trial["trial_id"],
        "condition": trial["condition"],
        "group": trial["group"],
        "ref_model": trial["ref_model"],
        "other_model": trial["other_model"],
        "feature_id": trial["feature_id"],
        "foil_feature_id": trial["foil_feature_id"],
        "a_position": trial["a_position"],
        "response": response_side,
        "chose_a": chose_a,
        "rt_ms": rt_ms,
        "server_timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }

    with open(RESPONSES_PATH, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writerow(row)

    session["cursor"] = cursor + 1
    return jsonify({"ok": True})


# @app.route("/images/<path:filename>")
# def images(filename):
#     return send_from_directory(os.path.join(DATA_DIR, "images"), filename)

@app.route("/images/<path:filename>")
def images(filename):
    directory = (Path(PROJECT_ROOT) / DATA_DIR / "images").resolve()
    full = directory / filename

    print("=" * 80)
    print("Request path:", request.path)
    print("filename:", filename)
    print("Directory:", directory)
    print("Resolved path:", full)
    print("Exists:", full.exists())
    print("Is file:", full.is_file())
    print("=" * 80)

    return send_from_directory(str(directory), filename)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="experiment_data", help="folder with trials.json + images/")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--host", default="127.0.0.1")
    args = parser.parse_args()

    DATA_DIR = args.data
    RESPONSES_PATH = os.path.join(DATA_DIR, "responses.csv")

    load_trials()
    ensure_csv()

    app.run(host=args.host, port=args.port, debug=False)