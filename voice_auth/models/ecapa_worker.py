"""ECAPA-TDNN embedding worker: a standalone script run by the ECAPA Python environment.

VoiceID's own environment has no PyTorch, so :mod:`voice_auth.models.ecapa_speaker`
starts this script once (with ``D:\\ECAPA-ENV\\Scripts\\python.exe -I``) and sends it
preprocessed audio. It must NOT import ``voice_auth``; it needs only numpy, torch and
speechbrain. It loads the pretrained model exactly as the independent experiments did
(``EncoderClassifier.from_hparams``, local files, ``LocalStrategy.COPY``, CPU, no
gradients), confirms the loaded weights equal the checkpoint, and never trains.

Protocol (binary pipes; responses use the real stdout, everything else goes to stderr):

* worker -> client, once:  ``ECAPA1 {"ready": true, ...}\\n`` or ``ECAPA1 {"ready": false, "error": ...}\\n``
* client -> worker:        ``{"id": n, "samples": k, "sample_rate": 16000}\\n`` + ``k`` float32 (little endian)
* worker -> client:        ``ECAPA1 {"id": n, "ok": true, "embedding": [...]}\\n`` or ``... "ok": false, "error"``
* an empty line or end of input stops the worker.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

PREFIX = "ECAPA1 "
MAX_SAMPLES = 16000 * 60  # one minute; VoiceID rejects recordings over 15 s anyway


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--savedir", required=True)
    args = parser.parse_args()

    out = sys.stdout.buffer           # protocol channel
    sys.stdout = sys.stderr           # any library print goes to stderr, never into the protocol

    def send(obj: dict) -> None:
        out.write((PREFIX + json.dumps(obj) + "\n").encode("utf-8"))
        out.flush()

    os.environ.setdefault("HF_HUB_OFFLINE", "1")          # never download
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    try:
        import numpy as np
        import torch
        from speechbrain.inference.speaker import EncoderClassifier
        from speechbrain.utils.fetching import LocalStrategy

        torch.set_grad_enabled(False)
        encoder = EncoderClassifier.from_hparams(source=args.model_dir, savedir=args.savedir,
                                                 run_opts={"device": "cpu"}, local_strategy=LocalStrategy.COPY)
        encoder.eval()
        checkpoint = torch.load(os.path.join(args.model_dir, "embedding_model.ckpt"), map_location="cpu",
                                weights_only=True)
        state = encoder.mods.embedding_model.state_dict()
        if not all(k in state and torch.equal(state[k], checkpoint[k]) for k in checkpoint):
            send({"ready": False, "error": "loaded weights do not match embedding_model.ckpt"})
            return 3
        import speechbrain
        send({"ready": True, "torch": torch.__version__, "speechbrain": speechbrain.__version__,
              "weights_match_checkpoint": True, "n_checkpoint_tensors": len(checkpoint)})
    except Exception as exc:  # report, never hang
        send({"ready": False, "error": f"{type(exc).__name__}: {exc}"})
        return 2

    stdin = sys.stdin.buffer
    while True:
        line = stdin.readline()
        if not line.strip():
            return 0
        try:
            header = json.loads(line)
            rid, n, sr = header.get("id"), int(header["samples"]), int(header["sample_rate"])
        except Exception as exc:  # the byte stream can no longer be trusted: stop (the client restarts)
            send({"id": None, "ok": False, "error": f"bad request header: {exc}"})
            return 4
        if not 0 < n <= MAX_SAMPLES:  # the payload length is unknown/unsafe: stop
            send({"id": rid, "ok": False, "error": f"invalid sample count {n}"})
            return 4
        try:
            raw = stdin.read(4 * n)
            if len(raw) != 4 * n:
                return 0  # client went away mid-request
            if sr != 16000:
                raise ValueError(f"ECAPA expects 16000 Hz audio, got {sr}")
            signal = np.frombuffer(raw, dtype="<f4").astype(np.float32)
            if not np.all(np.isfinite(signal)):
                raise ValueError("audio contains non-finite samples")
            emb = encoder.encode_batch(torch.from_numpy(signal.copy())[None]).squeeze().cpu().numpy()
            if emb.ndim != 1 or not np.all(np.isfinite(emb)):
                raise ValueError("model produced an invalid embedding")
            send({"id": rid, "ok": True, "embedding": [float(x) for x in emb]})
        except Exception as exc:
            send({"id": rid, "ok": False, "error": f"{type(exc).__name__}: {exc}"})


if __name__ == "__main__":
    sys.exit(main())
