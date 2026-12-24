import sys
from pathlib import Path

import cv2
import numpy as np
import pygame
import torch

from model import CNN

CELL = 20                 # screen pixels per grid cell
CANVAS = 28 * CELL        # 560 x 560 drawing area
PANEL = 300
BRUSH = 22                # brush radius in screen pixels
MODEL_PATH = Path(__file__).parent / "mnist_cnn.pth"


def load_model():
    if not MODEL_PATH.exists():
        sys.exit("mnist_cnn.pth not found. Run train.py first.")
    model = CNN()
    model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu", weights_only=True))
    model.eval()
    return model


def preprocess(canvas):
    """Make a drawing look like an MNIST image: digit fits 20x20, centred in 28x28."""
    ys, xs = np.nonzero(canvas)
    if len(xs) == 0:
        return None
    digit = canvas[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = digit.shape
    scale = 20 / max(h, w)
    new_w, new_h = max(1, round(w * scale)), max(1, round(h * scale))
    digit = cv2.resize(digit, (new_w, new_h), interpolation=cv2.INTER_AREA)

    image = np.zeros((28, 28), dtype=np.float32)
    top, left = (28 - new_h) // 2, (28 - new_w) // 2
    image[top:top + new_h, left:left + new_w] = digit

    # Shift so that the centre of mass is in the middle, as in MNIST
    m = cv2.moments(image)
    dx = 13.5 - m["m10"] / m["m00"]
    dy = 13.5 - m["m01"] / m["m00"]
    image = cv2.warpAffine(image, np.float32([[1, 0, dx], [0, 1, dy]]), (28, 28))
    return image / 255.0


def predict(model, image):
    x = torch.from_numpy((image - 0.1307) / 0.3081).float().reshape(1, 1, 28, 28)
    with torch.no_grad():
        return torch.softmax(model(x), dim=1)[0].tolist()


def to_surface(gray):
    rgb = np.stack([gray] * 3, axis=-1)
    return pygame.surfarray.make_surface(rgb.swapaxes(0, 1))


def draw_screen(screen, fonts, canvas, image, probs, button):
    big, small = fonts
    screen.fill((30, 30, 30))
    screen.blit(to_surface(canvas), (0, 0))
    for i in range(29):
        pygame.draw.line(screen, (60, 60, 60), (i * CELL, 0), (i * CELL, CANVAS))
        pygame.draw.line(screen, (60, 60, 60), (0, i * CELL), (CANVAS, i * CELL))

    x0 = CANVAS + 20
    best = int(np.argmax(probs)) if probs else None
    screen.blit(small.render("Prediction", True, (180, 180, 180)), (x0, 15))
    screen.blit(big.render("-" if best is None else str(best), True, (80, 220, 120)), (x0, 35))

    if image is not None:
        preview = to_surface((image * 255).astype(np.uint8))
        screen.blit(pygame.transform.scale(preview, (84, 84)), (x0 + 170, 40))
        screen.blit(small.render("Model sees", True, (180, 180, 180)), (x0 + 170, 15))

    for digit in range(10):
        y = 150 + digit * 32
        p = probs[digit] if probs else 0.0
        color = (80, 220, 120) if digit == best else (100, 140, 220)
        screen.blit(small.render(str(digit), True, (230, 230, 230)), (x0, y))
        pygame.draw.rect(screen, (60, 60, 60), (x0 + 25, y, 170, 18))
        pygame.draw.rect(screen, color, (x0 + 25, y, int(170 * p), 18))
        screen.blit(small.render(f"{p * 100:.1f}%", True, (230, 230, 230)), (x0 + 202, y))

    pygame.draw.rect(screen, (90, 90, 90), button, border_radius=6)
    screen.blit(small.render("Clear (C)", True, (255, 255, 255)), (button.x + 85, button.y + 10))
    screen.blit(small.render("Left: draw   Right: erase", True, (150, 150, 150)), (x0, 535))


def main():
    model = load_model()
    pygame.init()
    screen = pygame.display.set_mode((CANVAS + PANEL, CANVAS))
    pygame.display.set_caption("Digit recognition")
    fonts = (pygame.font.Font(None, 130), pygame.font.Font(None, 24))
    clock = pygame.time.Clock()
    button = pygame.Rect(CANVAS + 20, 485, 260, 36)

    canvas = np.zeros((CANVAS, CANVAS), dtype=np.uint8)
    image, probs, last = None, None, None
    running = True

    while running:
        changed = False
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                running = False
            elif (event.type == pygame.KEYDOWN and event.key == pygame.K_c) or (
                event.type == pygame.MOUSEBUTTONDOWN and button.collidepoint(event.pos)
            ):
                canvas[:] = 0
                changed = True
            elif event.type in (pygame.MOUSEBUTTONDOWN, pygame.MOUSEMOTION):
                left, _, right = pygame.mouse.get_pressed()
                x, y = event.pos
                if (left or right) and x < CANVAS:
                    color = 255 if left else 0
                    radius = BRUSH if left else BRUSH * 2
                    start = last or (x, y)
                    cv2.line(canvas, start, (x, y), color, radius * 2)
                    cv2.circle(canvas, (x, y), radius, color, -1)
                    last = (x, y)
                    changed = True
                else:
                    last = None
            elif event.type == pygame.MOUSEBUTTONUP:
                last = None

        if changed:
            image = preprocess(canvas)
            probs = None if image is None else predict(model, image)

        draw_screen(screen, fonts, canvas, image, probs, button)
        pygame.display.flip()
        clock.tick(60)

    pygame.quit()


if __name__ == "__main__":
    main()
