import sys, os, json, cv2, numpy as np
sys.path.insert(0, "scripts")
from vod_extract import stream as S
from vod_extract.source import Source
gid = sys.argv[1]
end = int(sys.argv[2]) if len(sys.argv) > 2 else 1200
gs = json.load(open(os.environ["MPL_PROJECT_ROOT"] + r"\data\processed\mpl_id_s18_games.json", encoding="utf-8"))["games"]
vod = [g for g in gs if g["game_id"] == gid][0]["vod"]
print(gid, "vod:", vod, flush=True)
src = Source(resolver=lambda: S.resolve_stream_url(vod["url"]))
print("height:", src.height, "duration:", src.duration, flush=True)
tiles = []
for t in range(0, end, 60):
    try:
        im = src.sample(float(t))
    except Exception as e:
        print(f"  {t}s ERROR {type(e).__name__}: {e}", flush=True); im = None
    if im is None: im = np.zeros((180, 320, 3), np.uint8)
    im = cv2.resize(im, (320, 180)); cv2.putText(im, f"{t}s", (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    tiles.append(im); print(f"  {t}s ok", flush=True)
while len(tiles) % 5: tiles.append(np.zeros((180, 320, 3), np.uint8))
rows = [np.hstack(tiles[i:i+5]) for i in range(0, len(tiles), 5)]
os.makedirs("sheets", exist_ok=True)
cv2.imwrite(f"sheets\\{gid}.jpg", np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 70])
print("saved sheets\\%s.jpg" % gid)
