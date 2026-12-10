import sys, os, json, cv2
sys.path.insert(0, "scripts")
from vod_extract import stream as S
from vod_extract.source import Source
gid, t = sys.argv[1], float(sys.argv[2])
gs = json.load(open(os.environ["MPL_PROJECT_ROOT"] + r"\data\processed\mpl_id_s18_games.json", encoding="utf-8"))["games"]
vod = [g for g in gs if g["game_id"] == gid][0]["vod"]
im = Source(resolver=lambda: S.resolve_stream_url(vod["url"])).sample(t)
h = im.shape[0]
os.makedirs("frames", exist_ok=True)
fn = f"frames\\{gid}_{int(t)}_strip.jpg"
cv2.imwrite(fn, im[int(h*0.70):h, :], [cv2.IMWRITE_JPEG_QUALITY, 85]); print("saved", fn, im.shape)
