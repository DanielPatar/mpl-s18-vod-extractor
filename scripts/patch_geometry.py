import shutil, sys
p = r"scripts\vod_extract\geometry.py"
s = open(p, encoding="utf-8").read().replace("\r\n", "\n")
if "name_centers_dark" in s:
    print("sudah dipatch"); sys.exit()
old = "    cs = name_centers(canon, int(b0), int(b5))\n    if len(cs) != 5:\n"
if s.count(old) != 1 or s.count("def fit_bounds(") != 1:
    print("GAGAL: isi geometry.py berbeda dari dugaan, tidak diubah"); sys.exit(1)
fn = '''NAME_DARK_THR = 110            # dark text on a light plate: max(B,G,R) below this


def name_centers_dark(canon: np.ndarray, x0: int, x1: int) -> list[float]:
    """Fallback for layouts with white plates and dark text (the white-text mask
    merges all plates into one blob there), so look at the dark text instead."""
    roi = canon[NAME_ROWS[0]:NAME_ROWS[1], x0:x1]
    if roi.size == 0:
        return []
    m = ((roi.max(axis=2) < NAME_DARK_THR) * 255).astype(np.uint8)
    m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_RECT, (15, 1)))
    n, _, st, _ = cv2.connectedComponentsWithStats(m, 8)
    out = [x0 + x + w / 2.0 for x, _y, w, _h, a in st[1:] if a > NAME_MIN_AREA and w >= NAME_MIN_W]
    return sorted(out)


'''
new = old + "        alt = name_centers_dark(canon, int(b0), int(b5))\n        if len(alt) == 5:\n            cs = alt\n    if len(cs) != 5:\n"
shutil.copy(p, p + ".bak")
s = s.replace("def fit_bounds(", fn + "def fit_bounds(", 1).replace(old, new, 1)
open(p, "w", encoding="utf-8", newline="\n").write(s)
print("patch diterapkan; cadangan di geometry.py.bak")
