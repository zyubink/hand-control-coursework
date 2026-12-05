"""Генерация PDF-заглушек под скриншоты приложения (этап 2 заменит их реальными)."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SPECS = [
    ("fig_app_ui.pdf",
     "ЗАГЛУШКА\n\nИнтерфейс приложения Air Mouse X (macOS):\nокно камеры, наложенные ориентиры, панели состояния.\n\nБудет заменён реальным скриншотом на этапе 2."),
    ("fig_hand_use.pdf",
     "ЗАГЛУШКА\n\nНатурное управление: кадр камеры с рукой пользователя\nи ориентирами MediaPipe Hands во время наведения и щипка.\n\nБудет заменён реальным скриншотом на этапе 2."),
]

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures") + os.sep

for name, text in SPECS:
    fig, ax = plt.subplots(figsize=(9, 5.06))
    ax.set_facecolor("#e8e8e8")
    ax.add_patch(plt.Rectangle((0.02, 0.06), 0.96, 0.88,
                               transform=ax.transAxes, fill=False,
                               edgecolor="#888888", lw=1.5))
    ax.text(0.5, 0.5, text, transform=ax.transAxes, ha="center", va="center",
            fontsize=13, color="#555555", linespacing=1.6)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xticks([])
    ax.set_yticks([])
    fig.savefig(OUT + name, format="pdf")
    plt.close(fig)
    print("written", OUT + name)
