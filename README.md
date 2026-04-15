# Hand Gesture Mouse Controller

Control your cursor and mouse buttons entirely with hand gestures in front of your webcam.

## Gesture Reference

| Hand shape | Action |
|---|---|
| Index finger up (others down) | **Move cursor** |
| Index + middle up (ring + pinky down) | **Freeze / Pause** — hold position |
| Pinch thumb tip to index tip | **Left click** |
| Fist (all fingers closed) | **Right click** |
| All four fingers up, hand held high | **Scroll up** |
| All four fingers up, hand held lower | **Scroll down** |

## Running

```bash
python3 main.py
```

### Keys while running

| Key | Action |
|-----|--------|
| `Q` / `ESC` | Quit |
| `+` | More cursor smoothing (slower but steadier) |
| `-` | Less cursor smoothing (faster but jitterier) |
| `m` | Toggle mirror preview |

## Project layout

```
main.py          – entry point, webcam loop, OpenCV HUD
gestures.py      – MediaPipe landmark → Gesture enum with hysteresis
mouse_control.py – GestureResult → pyautogui calls (smoothing, debounce)
```

## Tuning tips

- **Cursor too shaky?** Press `+` to raise smoothing, or increase `HOLD_FRAMES` in `gestures.py`.
- **Click fires accidentally?** Raise `PINCH_THRESHOLD` in `GestureRecogniser`.
- **Cursor doesn't reach screen edges?** Lower `cam_margin` in `MouseController` (default 0.15).
- **Wrong camera?** Change `CAMERA_INDEX` in `main.py`.

## Dependencies

```
mediapipe
opencv-python
pyautogui
pynput
```

Install: `pip3 install mediapipe opencv-python pyautogui pynput`
