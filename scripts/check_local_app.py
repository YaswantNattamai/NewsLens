"""Read-only smoke check of running servers and one previously analyzed event."""
import argparse
import requests


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--event-id", type=int)
    args = parser.parse_args()
    base = "http://127.0.0.1:8000"
    session = requests.Session()

    def get(url):
        response = session.get(url, timeout=180)
        response.raise_for_status()
        return response

    get("http://127.0.0.1:5173/")
    events = get(base + "/events").json()
    assert get("http://127.0.0.1:5173/api/events").json() == events
    basil = get(base + "/basil-events").json()["event_ids"]
    print(f"Frontend, backend and proxy OK; {len(basil)} BASIL events available.", flush=True)
    if not events:
        print("No analyzed events yet; pipeline verification still required.")
        return
    event_id = args.event_id or events[0]["id"]
    for endpoint in ["articles", "entities", "sentiment", "framing", "omission", "bias", "rewrites", "clusters"]:
        payload = get(f"{base}/events/{event_id}/{endpoint}").json()
        print(f"Event {event_id} /{endpoint}: OK ({len(payload)} top-level items)", flush=True)
    # Report generation is intentionally excluded: this is a read-only analysis check.
    print("Generation excluded; validate the exported model separately after Colab training.")


if __name__ == "__main__":
    main()
