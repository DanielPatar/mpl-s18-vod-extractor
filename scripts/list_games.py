import json, os, collections
p = os.environ["MPL_PROJECT_ROOT"] + r"\data\processed\mpl_id_s18_games.json"
games = json.load(open(p, encoding="utf-8"))["games"]
scopes = collections.Counter((g.get("vod") or {}).get("scope") for g in games)
print("total games:", len(games)); print("vod scope:", dict(scopes))
print("keys of first game:", list(games[0].keys()))
ok = [g for g in games if (g.get("vod") or {}).get("url") and (g["vod"].get("scope") == "game")]
print("single-game vods:", len(ok))
step = max(1, len(ok) // 10)
pick = ok[::step][:10]
open("games10.txt", "w").write("\n".join(g["game_id"] for g in pick))
print("\n".join(g["game_id"] for g in pick))
