"""Runs inside WSL (the only torch environment): `ml.infer_server`'s model, plus a line of running totals every few
seconds on stdout -- "stats <process cpu s> <gpu-busy s> <positions>" -- which the website's load monitor reads.

    python net_server.py <checkpoint> --port 6150 --authkey-stdin
"""

import argparse
import os
import sys
import threading
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "Non-GUI"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("--port", type=int, default=6150)
    args = ap.parse_args()
    authkey = sys.stdin.readline().strip().encode()

    from bots.inference_client import InferenceServer
    from ml.infer_server import load_torch_model

    model = load_torch_model(args.checkpoint, "cuda")
    inner, busy = model.predict_many, [0.0]

    def timed(requests):
        t = time.perf_counter()
        try:
            return inner(requests)
        finally:
            busy[0] += time.perf_counter() - t

    model.predict_many = timed
    server = InferenceServer(("127.0.0.1", args.port), authkey, model, max_batch_size=512, batch_window_seconds=0.002)

    def report():
        while True:
            print(f"stats {time.process_time():.3f} {busy[0]:.3f} {model.evaluations}", flush=True)
            time.sleep(3)

    def exit_with_parent():
        sys.stdin.read()  # the website closed our stdin: it's gone, so go too
        os._exit(0)

    threading.Thread(target=report, daemon=True).start()
    threading.Thread(target=exit_with_parent, daemon=True).start()
    print(f"ready {model.device}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
