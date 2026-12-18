import os

import numpy as np

from .stream import Smoother, p_right, windows

NAMES = ["left", "right"]
STEP = 0.5


def run(model, X, y, sfreq, n_trials=10, fps=30, headless=False):
    if headless:
        os.environ["SDL_VIDEODRIVER"] = "dummy"
    import pygame

    pygame.init()
    W, H = 800, 360
    screen = pygame.display.set_mode((W, H))
    pygame.display.set_caption("eegkit")
    font = pygame.font.SysFont(None, 28)
    clock = pygame.time.Clock()

    hits = 0
    total = min(n_trials, len(X))
    for i in range(total):
        sm = Smoother()
        x = W / 2
        for t, win in windows(X[i], sfreq, step=STEP):
            p = sm.update(p_right(model, win))
            target = W / 2 + (p - 0.5) * 2 * (W / 2 - 40)
            for _ in range(int(STEP * fps)):
                for ev in pygame.event.get():
                    if ev.type == pygame.QUIT:
                        pygame.quit()
                        return None
                x += (target - x) * 0.15
                screen.fill((20, 22, 30))
                pygame.draw.line(screen, (70, 70, 90), (W / 2, 0), (W / 2, H), 1)
                pygame.draw.circle(screen, (90, 200, 140), (int(x), H // 2), 24)
                lines = [f"trial {i + 1}/{total}   t = {t:.1f}s",
                         f"imagined: {NAMES[y[i]]}",
                         f"p(right) = {sm.p:.2f}"]
                for k, text in enumerate(lines):
                    screen.blit(font.render(text, True, (220, 220, 230)), (20, 16 + 28 * k))
                pygame.display.flip()
                clock.tick(0 if headless else fps)
        hits += int(sm.p > 0.5) == y[i]
    pygame.quit()
    return hits / total
