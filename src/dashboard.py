"""Embed the fitted ensemble for offline use. The browser never calls a server."""
import base64
import json
from src.features import NUMERIC, LABELS
from src.modeling.predict import CHECKS, LIMITS, load
from src.sources import ROOT


def pack(tree):
    t = tree.tree_
    return [[int(t.children_left[i]), int(t.children_right[i]), int(t.feature[i]),
             float(t.threshold[i]), float(t.value[i, 0, 0]), float(t.weighted_n_node_samples[i])]
            for i in range(t.node_count)]


def build():
    pipe, info = load()
    est = pipe["model"]
    boost = info["selected"] == "Gradient Boosting"
    categories = pipe["prep"].named_transformers_["soil"][-1].categories_[0].tolist()
    demo = {"info": info, "fields": NUMERIC, "labels": LABELS, "limits": LIMITS, "checks": CHECKS,
            "categories": categories,
            "profiles": [json.loads((ROOT / f"examples/{k}.json").read_text(encoding="utf8"))
                         for k in ["farm", "hot", "cool"]],
            "base": float(est.init_.constant_[0, 0]) if boost else 0,
            "scale": est.learning_rate if boost else 1 / len(est.estimators_),
            "trees": [pack(t[0] if boost else t) for t in est.estimators_]}
    folder = ROOT / "dashboard"
    html = (folder / "template.html").read_text(encoding="utf8")
    html = html.replace("%%DATA%%", json.dumps(demo, separators=(",", ":")).replace("</", "<\\/"))
    html = html.replace("%%PHOTO%%", base64.b64encode((folder / "arlington.jpg").read_bytes()).decode())
    (ROOT / "MaizeDemo.html").write_text(html, encoding="utf8")


if __name__ == "__main__":
    build()
