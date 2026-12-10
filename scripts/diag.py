import json, sys
d = json.load(open(sys.argv[1], encoding="utf-8"))
def walk(x):
    if isinstance(x, dict):
        if "position" in x and "heroes_seen" in x:
            print(x["position"], x.get("status"), x.get("hero"), "reads", x.get("n_reads"), "margin", x.get("min_margin"), "seen", x.get("heroes_seen"))
        for v in x.values(): walk(v)
    elif isinstance(x, list):
        for v in x: walk(v)
walk(d)
