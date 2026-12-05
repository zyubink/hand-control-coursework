# Фрагмент hand_control_x/gesture_engine.py: откат курсора при клике
# и распознавание щипка с гистерезисом порогов и дебаунсом.
def rewind(self, t):
    """Вернуть курсор туда, где он был до начала щипка: пальцы, сходясь, слегка дёргают руку."""
    when = self._cand_since - Config.CLICK_REWIND
    approach = next((h[0] for h in reversed(self.hist)
                     if h[3] is not None and h[3] > Config.PINCH_APPROACH), None)
    if approach is not None:
        when = min(when, approach)
    when = max(when, t - 0.4)
    past = next((h for h in reversed(self.hist) if h[0] <= when),
                self.hist[0] if self.hist else None)
    if past:
        self.cur_x, self.cur_y = past[1], past[2]
        self.last_set = (int(round(self.cur_x)), int(round(self.cur_y)))
        self.mouse.move_to(*self.last_set)
    self.freeze_cursor()

# ---------------- щипки ----------------

def detect_pinch(self, w, palm, up):
    """Какой палец касается большого ('index'/'middle'/'ring'/None), с защитой от мигания."""
    tips = {"index": INDEX_TIP, "middle": MIDDLE_TIP, "ring": RING_TIP, "pinky": PINKY_TIP}
    d = {f: d3(w[THUMB_TIP], w[tip]) / palm for f, tip in tips.items()}
    self.touch = d
    self.pinch_dist = min(d[f] for f in ("index", "middle", "ring"))
    scale = self.touch_scale
    pinch_on, pinch_off = self.pinch_on * scale, self.pinch_off * scale
    if self.pinch_rearm:
        if self.pinch_dist >= pinch_off:
            self.pinch_rearm = False
        else:
            return None
    if self.pinch and d[self.pinch] < pinch_off:
        raw = self.pinch                       # уже зажатый щипок держим до порога отпускания
    else:
        # начать щипок можно только с поднятыми остальными пальцами - не путается с кулаком
        allowed = {"index": up["middle"] or up["ring"] or up["pinky"],
                   "middle": up["index"] or up["ring"] or up["pinky"],
                   "ring": up["index"] and up["middle"] and up["pinky"]}
        ok = {f: d[f] for f in allowed if allowed[f]}
        best = min(ok, key=ok.get) if ok else None
        raw = best if best and ok[best] < pinch_on else None
    if raw == self._cand:
        self._cand_count += 1
    else:
        self._cand, self._cand_count, self._cand_since = raw, 1, self._now
    if self._cand_count >= Config.DEBOUNCE_FRAMES and self._now - self._cand_since >= 0.025:
        self.pinch = self._cand
    return self.pinch
