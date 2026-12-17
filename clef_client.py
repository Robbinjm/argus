"""Load Clef-flash once, then ask it as many times as you like.

    from clef_client import load, ask
    clef = load()                                   # ~4 s from a warm disk cache
    ask(clef, "Checkout is down for everyone.", {"urgent": {"type": "noul"}})
    # -> {'urgent': {'type': 'noul', 'noul': 0.97}}

Interactive use:  python -i -c "from clef_client import *; clef = load()"
"""
import sys

from huggingface_hub import snapshot_download


def load(model_id: str = "Cloudflare/clef-flash"):
    path = snapshot_download(model_id)
    sys.path.insert(0, path)
    from joint_schema_model import load_release_model, systemone

    model, processor = load_release_model(path, device="cuda")
    return {"model": model, "processor": processor, "systemone": systemone,
            "name": model_id.split("/")[-1].lower()}


def ask(clef, state, questions, images=None, videos=None, full=False):
    """state: any string or JSON value. questions: {id: {"type":..., "instructions":..., "criteria":...}}.
    images: list of PIL images. Returns the answers dict (or the whole response with full=True)."""
    request = {"model": clef["name"], "state": state, "questions": questions}
    if images:
        request["images"] = images
    if videos:
        request["videos"] = videos
    response = clef["systemone"](clef["model"], clef["processor"], request)
    return response if full else response["answers"]
