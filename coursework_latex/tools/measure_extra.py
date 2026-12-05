"""Дополнительные измерения для главы 4 (по сценариям unit-тестов пакета)."""
import math
import statistics
import sys
import types
from unittest.mock import patch

PROJECT = "/Users/a1111/Desktop/ai/deepseek/курсовая/hand control project/unified"
sys.path.insert(0, PROJECT)

from hand_control_x.config import Config  # noqa: E402
import hand_control_x.gesture_engine as ge  # noqa: E402
from hand_control_x.cursor_engine import CursorPredictor  # noqa: E402
from hand_control_x.calibration import Calibration  # noqa: E402

out = {}


def hand(x=0.45, side='Right', pinch=False, fist=False):
    world = [types.SimpleNamespace(x=0., y=0., z=0.) for _ in range(21)]
    world[0] = types.SimpleNamespace(x=0., y=0.09, z=0.)
    for base, px in ((5, -.03), (9, -.01), (13, .01), (17, .03)):
        shape = ((0, 0), (-.03, -.01), (-.02, -.035), (0, -.035)) if fist else (
            (0, 0), (-.04, 0), (-.065, 0), (-.085, 0))
        for offset, (py, pz) in enumerate(shape):
            world[base + offset] = types.SimpleNamespace(x=px, y=py, z=pz)
    world[4] = types.SimpleNamespace(x=-.075, y=0., z=-.015)
    if pinch:
        world[8] = types.SimpleNamespace(x=-.05, y=-.03, z=-.03)
        world[4] = types.SimpleNamespace(x=-.046, y=-.026, z=-.03)
    lm = [types.SimpleNamespace(x=x + p.x * 2, y=.45 + p.y * 2, z=p.z) for p in world]
    return lm, world, side


class MockMouse:
    screen_width, screen_height = 3840, 2160

    def __init__(self, holder):
        self.holder = holder

    def position(self):
        return self.holder['pos']

    def move_to(self, x, y):
        self.holder['pos'] = (x, y)

    def start_drag(self): pass
    def stop_drag(self): pass
    def left_click(self): pass
    def right_click(self): pass
    def double_click(self): pass
    def scroll(self, dy): pass
    def freeze(self, ms): pass


# --- 1. равномерность движения между редкими кадрами ---
p = CursorPredictor((0, 0))
previous_sample = -1
positions = []
for i in range(360):
    now = i / 120
    sample = int(max(0, now - .02) * 20)
    if sample != previous_sample:
        p.submit((600 * sample / 20, 0), sample / 20)
        previous_sample = sample
    x = p.advance(now)[0]
    if i > 60:
        positions.append(x)
speeds = [(b - a) * 120 for a, b in zip(positions, positions[1:])]
out["smooth_cv"] = statistics.pstdev(speeds) / statistics.mean(speeds)
out["smooth_mean_speed"] = statistics.mean(speeds)

# --- 2. точность DPI-пути (0,5 дюйма руки -> 500 пкс) ---
holder = {'pos': (800, 500)}
with patch.object(ge, 'load_settings', return_value={}), \
     patch.object(ge, 'save_setting'):
    c = ge.Controller(mouse=MockMouse(holder))
c.cursor_thread = types.SimpleNamespace()
for i in range(60):
    distance = min(1., max(0., (i - 15) / 15)) * .5 * Config.INCH
    lm, world, _ = hand(.45 + distance * 2)
    c.update(lm, world, i / 30, (640, 480))
    c.render_cursor(i / 30 + .01)
    c.render_cursor(i / 30 + .026)
out["dpi_path_px"] = c.cur_x - 800
out["dpi_path_err_px"] = abs(c.cur_x - 800 - 500)
c.release()

# --- 3. калибровка: пороги по синтетическим записям ---
data = {"open": [], "fist": [], "pinch": []}
for s, bends, pinch_d in (("open", 20, 0.5), ("fist", 100, 0.5), ("pinch", 25, 0.08)):
    for k in range(20):
        data[s].append({
            "bends": {f: bends + (k % 3) * 2 for i, f in enumerate(("index", "middle", "ring", "pinky"))},
            "pinch": pinch_d + (k % 3) * 0.01,
            "pos": (k * 0.001, k * 0.001), "speed": 0.05})
result, problem = Calibration.compute(data)
out["calib"] = result
out["calib_problem"] = problem

# --- 4. HandLock: перестановка рук и однокадровая рука (как в тесте) ---
lock = c.lock
own, _, _ = hand(.3)
other, _, _ = hand(.8)
seq = []
seq.append(("first", lock.pick([(own, 'Right')], 0., 1.5)))
lock.pick([(own, 'Right')], .033, 1.5)
seq.append(("second", lock.pick([(own, 'Right')], .066, 1.5)))
mis = 0
for i in range(3, 20):
    dets = [(other, 'Right'), (own, 'Right')] if i % 2 else [(own, 'Right'), (other, 'Right')]
    if dets[lock.pick(dets, i / 30, 1.5)][0] is not own:
        mis += 1
seq.append(("misses_after_reorder", mis))
seq.append(("one_frame_other", lock.pick([(other, 'Right')], .7, 1.5)))
out["handlock"] = seq

print(out)
