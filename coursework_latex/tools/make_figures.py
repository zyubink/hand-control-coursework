"""Генерация графиков для курсовой по реальному коду проекта Air Mouse X.

Запуск:  .venv/bin/python tools/make_figures.py
Импортирует hand_control_x (filter, cursor_engine, gesture_engine, depth_engine).
"""
import math
import os
import sys
import types
from unittest.mock import patch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

PROJECT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..",
                                       "hand control project", "unified"))
sys.path.insert(0, PROJECT)

FIG = os.path.join(os.path.dirname(__file__), "..", "figures")
os.makedirs(FIG, exist_ok=True)

for name in ("Times New Roman.ttf", "Times New Roman Bold.ttf"):
    path = os.path.join("/System/Library/Fonts/Supplemental", name)
    if os.path.exists(path):
        font_manager.fontManager.addfont(path)
plt.rcParams.update({
    "font.family": "Times New Roman",
    "font.size": 10,
    "axes.titlesize": 10,
    "axes.labelsize": 10,
    "legend.fontsize": 9,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "figure.dpi": 200,
    "savefig.bbox": "tight",
})

from hand_control_x.filter import OneEuroFilter, PointSmoother          # noqa: E402
from hand_control_x.cursor_engine import CursorPredictor                 # noqa: E402

results = {}


def save(fig, name):
    fig.savefig(os.path.join(FIG, name))
    plt.close(fig)
    print(f"saved {name}")


# ---------------------------------------------------------------- рис. 1: фильтры
def fig_noise_filter():
    dt = 1 / 30.0
    rng = np.random.default_rng(7)
    # типичное наведение: покой -> движение -> покой
    segments = []
    t = np.arange(0, 6.0, dt)
    x_true = np.where(t < 2.0, 0.0, np.where(t < 4.0, 200.0 * (t - 2.0), 400.0))
    x_raw = x_true + rng.normal(0, 5.0, t.size)

    euro = OneEuroFilter(min_cutoff=1.0, beta=0.05)
    x_euro = np.array([euro.filter(v, ts) for v, ts in zip(x_raw, t)])

    from hand_control_x.filter import LowPassFilter
    lp = LowPassFilter(0.3)
    x_ema = np.array([lp.filter(v) for v in x_raw])

    rest_mask = (t < 1.5) | (t > 4.5)
    move_mask = (t > 2.5) & (t < 4.0)
    results["rms_rest_raw_px"] = float(np.sqrt(np.mean((x_raw[rest_mask] - x_true[rest_mask]) ** 2)))
    results["rms_rest_ema_px"] = float(np.sqrt(np.mean((x_ema[rest_mask] - x_true[rest_mask]) ** 2)))
    results["rms_rest_euro_px"] = float(np.sqrt(np.mean((x_euro[rest_mask] - x_true[rest_mask]) ** 2)))
    results["lag_ema_px"] = float(np.mean(np.abs(x_ema[move_mask] - x_true[move_mask])))
    results["lag_euro_px"] = float(np.mean(np.abs(x_euro[move_mask] - x_true[move_mask])))

    fig, (a1, a2) = plt.subplots(2, 1, figsize=(6.4, 4.4), sharex=True)
    a1.plot(t, x_raw, color="#9db4d0", lw=0.6, label="измерение (шум σ = 5 пкс)")
    a1.plot(t, x_true, color="#1f77b4", lw=1.6, label="истинная траектория")
    a1.plot(t, x_ema, color="#d62728", lw=1.2, label="ЭМА (α = 0,3)")
    a1.plot(t, x_euro, color="#2ca02c", lw=1.2, label="1-Euro (fmin = 1 Гц, β = 0,05)")
    a1.set_ylabel("координата, пкс")
    a1.legend(ncol=2, loc="upper left")
    a1.set_title("а) сглаживание дрожания руки (30 Гц): покой 2 с, движение 200 пкс/с, покой")
    a2.plot(t, np.abs(x_ema - x_true), color="#d62728", lw=1.0, label="ЭМА")
    a2.plot(t, np.abs(x_euro - x_true), color="#2ca02c", lw=1.0, label="1-Euro")
    a2.set_ylabel("|ошибка|, пкс")
    a2.set_xlabel("время, с")
    a2.set_title("б) модуль ошибки: в покое ЭМА и 1-Euro подавляют шум, в движении ЭМА отстаёт")
    a2.legend(loc="upper left")
    fig.tight_layout()
    save(fig, "fig_noise_filter.pdf")


# ------------------------------------------------------- рис. 2: прогноз курсора
def fig_prediction():
    rng = np.random.default_rng(13)
    speeds = {}
    for fps in (24, 30, 60):
        p = CursorPredictor((0, 0))
        pred_err, held_err = [], []
        last_sample = -1
        for tick in range(240):
            now = tick / 60.0
            sample = int(max(0, now - 0.02) * fps)
            if sample != last_sample:
                t_s = sample / fps
                p.submit((600.0 * t_s + rng.normal(0, 3.0), 0), t_s)
                last_sample = sample
            out = p.advance(now)[0]
            if tick > 20:
                pred_err.append(abs(600.0 * now - out))
                held_err.append(abs(600.0 * now - 600.0 * last_sample / fps))
        speeds[fps] = (float(np.mean(pred_err)), float(np.mean(held_err)))
    results["predict_24"] = speeds[24]
    results["predict_30"] = speeds[30]
    results["predict_60"] = speeds[60]

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.4, 3.0))
    # а) фрагмент траектории при 24 fps (предиктор прогрет заранее)
    p = CursorPredictor((0, 0))
    for tick in range(12):   # прогрев до окна отображения
        now = 0.3 + tick / 60.0
        s = int(max(0, now - 0.02) * 24)
        p.submit((600.0 * s / 24 + rng.normal(0, 3.0), 0), s / 24)
        p.advance(now)
    nows, outs, holds, trues = [], [], [], []
    last = -1
    for tick in range(18):
        now = 0.5 + tick / 60.0
        s = int(max(0, now - 0.02) * 24)
        if s != last:
            p.submit((600.0 * s / 24 + rng.normal(0, 3.0), 0), s / 24)
            last = s
        outs.append(p.advance(now)[0])
        holds.append(600.0 * last / 24)
        trues.append(600.0 * now)
        nows.append(now)
    a1.plot(nows, trues, color="#1f77b4", lw=1.6, label="истинное положение")
    a1.plot(nows, holds, color="#d62728", lw=1.1, label="без прогноза (удержание)")
    a1.plot(nows, outs, color="#2ca02c", lw=1.1, label="с прогнозом 60 мс")
    a1.set_xlabel("время, с")
    a1.set_ylabel("координата, пкс")
    a1.legend(loc="upper left")
    a1.set_title("а) фрагмент движения 600 пкс/с, камера 24 Гц")
    fps_list = [24, 30, 60]
    held = [speeds[f][1] for f in fps_list]
    pred = [speeds[f][0] for f in fps_list]
    x_pos = np.arange(3)
    b1 = a2.bar(x_pos - 0.18, held, 0.36, color="#d62728", label="без прогноза")
    b2 = a2.bar(x_pos + 0.18, pred, 0.36, color="#2ca02c", label="с прогнозом")
    a2.bar_label(b1, fmt="%.1f", fontsize=8)
    a2.bar_label(b2, fmt="%.1f", fontsize=8)
    a2.set_xticks(x_pos, ["24 Гц", "30 Гц", "60 Гц"])
    a2.set_ylabel("средняя |ошибка|, пкс")
    a2.set_ylim(0, max(held) * 1.15)
    a2.legend()
    a2.set_title("б) средняя ошибка за 4 с движения")
    fig.tight_layout()
    save(fig, "fig_prediction.pdf")


# ------------------------------------------------- рис. 3: залипание в покое
def fig_stick():
    import hand_control_x.gesture_engine as ge
    from hand_control_x.config import Config

    class Mouse:
        screen_width, screen_height = 1920, 1080
        def position(self): return (0, 0)
        def move_to(self, *a): pass
        def start_drag(self): pass
        def stop_drag(self): pass
        def left_click(self): pass
        def right_click(self): pass
        def double_click(self): pass
        def scroll(self, dy): pass
        def freeze(self, ms): pass

    with patch.object(ge, "load_settings", return_value={}), \
         patch.object(ge, "save_setting"):
        c = ge.Controller(mouse=Mouse())

    palm_px = 120.0
    dt = 1 / 30.0
    t = np.arange(0, 3.0, dt)
    rng = np.random.default_rng(11)
    x_in = np.where(t < 1.5,
                    0.004 * np.sin(2 * math.pi * 0.5 * t) + rng.normal(0, 0.002, t.size),
                    0.05 + 0.004 * np.sin(2 * math.pi * 0.5 * t) + rng.normal(0, 0.002, t.size))
    x_in *= palm_px
    x_out = np.array([c.stick(v, 0.0, ts, palm_px)[0] for v, ts in zip(x_in, t)])
    rest_win = (t > 0.6) & (t < 1.45)
    results["stick_frozen_sd_px"] = float(np.std(x_out[rest_win]))
    results["stick_jump_px"] = float(np.max(np.abs(np.diff(x_out[t > 1.45]))))

    fig, a = plt.subplots(figsize=(6.4, 2.9))
    a.plot(t, x_in / palm_px, color="#9db4d0", lw=0.7, label="вход (центр ладони)")
    a.plot(t, x_out / palm_px, color="#2ca02c", lw=1.4, label="выход (курсор)")
    a.axvline(1.5, color="gray", ls="--", lw=0.8)
    a.text(1.52, 0.045, "рука начала движение", fontsize=8, color="gray")
    a.axhline(0, color="black", lw=0.5)
    a.set_xlabel("время, с")
    a.set_ylabel("смещение, доли ладони")
    a.set_title("Залипание в покое: курсор неподвижен при дрожании руки и плавно трогается без выброса")
    a.legend(loc="upper left")
    fig.tight_layout()
    save(fig, "fig_stick.pdf")


# --------------------------------------------------- рис. 4: глубина и DPI
def fig_depth():
    from hand_control_x import depth_engine
    from hand_control_x.depth_engine import DepthEngine

    class FakeClock:
        def __init__(self): self.t = 0.0
        def time(self): self.t += 1 / 30.0; return self.t
    depth_engine.time = FakeClock()   # кадры идут с частотой камеры

    fx = 0.82 * 640.0
    palm_cm = 9.28
    engine = DepthEngine(640, 480)
    rng = np.random.default_rng(5)
    z_true = np.linspace(25.0, 90.0, 14)
    z_est = []
    model = engine.model_points_3d  # настоящая анатомическая модель ладони
    for z in z_true:
        scale = fx * palm_cm / z + rng.normal(0, 1.2)
        # проекция 5 точек модели на плоскость кадра + шум детектора
        mcp_px = [(fx * X / z + 320 + rng.normal(0, 0.8),
                   fx * Y / z + 240 + rng.normal(0, 0.8)) for X, Y, _ in model]
        landmarks = [(0, 0)] * 21
        for i, idx in enumerate(engine.mcp_indices):
            landmarks[idx] = mcp_px[i]
        r = max(4.0, scale * 0.5)
        for i in range(21):
            if i in engine.mcp_indices:
                continue
            ang = i / 21.0 * 2 * math.pi
            landmarks[i] = (320 + r * math.cos(ang) + rng.normal(0, 0.8),
                            240 + r * math.sin(ang) + rng.normal(0, 0.8))
        data = engine.estimate(landmarks, float(scale))
        z_est.append(data.z_cm)

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.4, 2.9))
    errs = np.abs(np.array(z_est) - z_true)
    results["depth_mean_err_cm"] = float(np.mean(errs))
    results["depth_max_err_cm"] = float(np.max(errs))
    a1.plot(z_true, z_true, color="#1f77b4", lw=1.2, label="истинное расстояние")
    a1.plot(z_true, z_est, color="#2ca02c", lw=1.2, marker="o", ms=3,
            label="оценка движка глубины")
    a1.set_xlabel("истинное расстояние, см")
    a1.set_ylabel("оценка, см")
    a1.set_title("а) оценка расстояния до руки")
    a1.legend(loc="upper left")

    zz = np.linspace(20, 100, 200)
    comp = np.clip(zz / 50.0, 0.65, 1.65)
    a2.plot(zz, comp, color="#2ca02c", lw=1.4)
    a2.axvspan(20, 32, color="#ffd24d", alpha=0.35, label="зона «близко»")
    a2.axvspan(32, 78, color="#50e678", alpha=0.25, label="зона «оптимально»")
    a2.axvspan(78, 100, color="#2896ff", alpha=0.25, label="зона «далеко»")
    a2.set_xlabel("расстояние до руки, см")
    a2.set_ylabel("множитель чувствительности")
    a2.set_ylim(0.5, 1.8)
    a2.set_title("б) автокомпенсация DPI по глубине")
    a2.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    save(fig, "fig_depth.pdf")


# ----------------------------------------------- рис. 5: точность клика, ревинд
def fig_click_rewind():
    import hand_control_x.gesture_engine as ge
    from hand_control_x.config import Config

    def hand(x=0.45, pinch_k=0.0):
        """pinch_k: 0 — открытая ладонь, 1 — щипок (пальцы плавно сходятся)."""
        world = [types.SimpleNamespace(x=0., y=0., z=0.) for _ in range(21)]
        world[0] = types.SimpleNamespace(x=0., y=0.09, z=0.)
        for base, px in ((5, -.03), (9, -.01), (13, .01), (17, .03)):
            shape = ((0, 0), (-.04, 0), (-.065, 0), (-.085, 0))
            for offset, (py, pz) in enumerate(shape):
                world[base + offset] = types.SimpleNamespace(x=px, y=py, z=pz)
        # большой палец: далеко от указательного -> вплотную к нему
        w4_open = (-.06, .06, -.02)
        w4_pinch = (-.046, -.026, -.03)
        w8_pinch = (-.05, -.03, -.03)
        k = pinch_k
        world[4] = types.SimpleNamespace(
            x=w4_open[0] + k * (w4_pinch[0] - w4_open[0]),
            y=w4_open[1] + k * (w4_pinch[1] - w4_open[1]),
            z=w4_open[2] + k * (w4_pinch[2] - w4_open[2]))
        if k > 0:
            world[8] = types.SimpleNamespace(
                x=world[8].x + k * (w8_pinch[0] - world[8].x),
                y=world[8].y + k * (w8_pinch[1] - world[8].y),
                z=world[8].z + k * (w8_pinch[2] - world[8].z))
        lm = [types.SimpleNamespace(x=x + p.x * 2, y=.45 + p.y * 2, z=p.z) for p in world]
        return lm, world

    class Mouse:
        screen_width, screen_height = 1920, 1080
        def __init__(self, holder): self.holder = holder
        def position(self): return self.holder["pos"]
        def move_to(self, x, y): self.holder["pos"] = (x, y)
        def start_drag(self): self.holder["events"].append(("down", self.holder["pos"]))
        def stop_drag(self): self.holder["events"].append(("up", self.holder["pos"]))
        def left_click(self): self.holder["events"].append(("click", self.holder["pos"]))
        def right_click(self): pass
        def double_click(self): pass
        def scroll(self, dy): pass
        def freeze(self, ms): pass

    def trial(rewind_s, drift, pinch_shift, rng):
        holder = {"pos": (100, 500), "events": []}
        mouse = Mouse(holder)
        with patch.object(ge, "load_settings", return_value={}), \
             patch.object(ge, "save_setting"):
            c = ge.Controller(mouse=mouse)
        c.cursor_thread = types.SimpleNamespace()   # ручной такт
        old_rewind = Config.CLICK_REWIND
        Config.CLICK_REWIND = rewind_s
        try:
            # 1 с прицеливания: рука движется к цели (не в покое) с дрожью
            for i in range(30):
                t = i / 30.0
                lm, w = hand(0.45 + drift * i / 30 + rng.normal(0, 0.004))
                c.update(lm, w, t, (640, 480))
                c.render_cursor(t + 0.02)
            pos_before = c.cur_x
            # щипок развивается ~0,17 с и удерживается; рука продолжает движение
            # к цели, сведение пальцев дополнительно смещает ладонь
            for i in range(30, 45):
                t = i / 30.0
                k = min(1.0, (i - 30) / 5.0)
                lm, w = hand(0.45 + drift * i / 30 + pinch_shift * k
                             + rng.normal(0, 0.004), pinch_k=k)
                c.update(lm, w, t, (640, 480))
                c.render_cursor(t + 0.02)
            downs = [e for e in holder["events"] if e[0] == "down"]
            click_x = downs[0][1][0] if downs else pos_before
            return pos_before, click_x
        finally:
            Config.CLICK_REWIND = old_rewind
            c.release()

    rng = np.random.default_rng(3)
    rewind_err, plain_err = [], []
    for _ in range(40):
        drift = rng.uniform(0.03, 0.09)          # быстрая рука: 1,9–5,8 см/с
        pinch_shift = rng.uniform(0.002, 0.006) # смещение ладони при сведении пальцев
        before, click_x = trial(0.12, drift, pinch_shift, rng)
        rewind_err.append(abs(click_x - before))
        before, click_x = trial(0.0, drift, pinch_shift, rng)
        plain_err.append(abs(click_x - before))
    results["rewind_mean_px"] = float(np.mean(rewind_err))
    results["plain_mean_px"] = float(np.mean(plain_err))

    fig, a = plt.subplots(figsize=(6.4, 2.7))
    a.boxplot([rewind_err, plain_err], tick_labels=["с ревиндом (120 мс)", "без ревинда"],
              widths=0.4)
    a.set_ylabel("смещение клика за время щипка, пкс")
    a.set_title("Смещение точки клика при сведении пальцев (40 испытаний)")
    fig.tight_layout()
    save(fig, "fig_click_rewind.pdf")


if __name__ == "__main__":
    fig_noise_filter()
    fig_prediction()
    fig_stick()
    fig_depth()
    fig_click_rewind()
    print("RESULTS", results)
