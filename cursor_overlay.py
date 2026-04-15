"""
Small floating crosshair window that moves to follow the real cursor.
Uses python-xlib (already installed via pynput) to reposition the window
each frame — no transparency/compositor support needed.
"""

import threading
import pygame
from Xlib import display as xdisplay
from pynput.mouse import Controller as MouseController

WIN_SIZE   = 54   # window width & height in pixels
HALF       = WIN_SIZE // 2
CROSS_SIZE = 20   # crosshair arm half-length
CROSS_T    = 3    # arm thickness
DOT_R      = 7    # centre dot radius

BG         = (30,  30,  30)   # dark background so it's visible on any screen
COL_WHITE  = (255, 255, 255)
COL_GREEN  = (0,   220,  70)
COL_DARK   = (0,     0,   0)


class CursorOverlay:
    def __init__(self):
        self._stop   = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self._thread.start()

    def stop(self):
        self._stop.set()

    def _run(self):
        pygame.init()

        # Borderless window
        screen = pygame.display.set_mode((WIN_SIZE, WIN_SIZE), pygame.NOFRAME)
        pygame.display.set_caption("__cursor_dot__")

        # Grab the underlying X11 window so we can move it cheaply
        wm_info  = pygame.display.get_wm_info()
        xdisp    = xdisplay.Display()
        xwin     = xdisp.create_resource_object("window", wm_info["window"])

        # Always-on-top via EWMH _NET_WM_STATE_ABOVE
        try:
            NET_WM_STATE       = xdisp.intern_atom("_NET_WM_STATE")
            NET_WM_STATE_ABOVE = xdisp.intern_atom("_NET_WM_STATE_ABOVE")
            root = xdisp.screen().root
            from Xlib.protocol import event as xevent
            ev = xevent.ClientMessage(
                window       = xwin,
                client_type  = NET_WM_STATE,
                data         = (32, [1, NET_WM_STATE_ABOVE, 0, 1, 0]),
            )
            root.send_event(ev, event_mask=0x180000)
            xdisp.flush()
        except Exception:
            pass

        mouse = MouseController()
        clock = pygame.time.Clock()
        frame = self._make_frame()

        last_pos = None

        while not self._stop.is_set():
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    self._stop.set()

            mx, my = mouse.position
            pos    = (int(mx) - HALF, int(my) - HALF)

            # Only move the X window when position changes
            if pos != last_pos:
                xwin.configure(x=pos[0], y=pos[1])
                xdisp.flush()
                last_pos = pos

            screen.blit(frame, (0, 0))
            pygame.display.flip()
            clock.tick(60)

        pygame.quit()

    def _make_frame(self):
        """Pre-render the crosshair onto a surface (static, drawn once)."""
        surf = pygame.Surface((WIN_SIZE, WIN_SIZE))
        surf.fill(BG)

        cx, cy = HALF, HALF
        s, t = CROSS_SIZE, CROSS_T

        # Shadow
        pygame.draw.line(surf, COL_DARK, (cx-s+1, cy+1), (cx+s+1, cy+1), t+2)
        pygame.draw.line(surf, COL_DARK, (cx+1, cy-s+1), (cx+1, cy+s+1), t+2)
        # White arms
        pygame.draw.line(surf, COL_WHITE, (cx-s, cy), (cx+s, cy), t)
        pygame.draw.line(surf, COL_WHITE, (cx, cy-s), (cx, cy+s), t)
        # Outline dot
        pygame.draw.circle(surf, COL_DARK,  (cx, cy), DOT_R + 2)
        # Green dot
        pygame.draw.circle(surf, COL_GREEN, (cx, cy), DOT_R)

        return surf


def start_overlay() -> CursorOverlay:
    ov = CursorOverlay()
    ov.start()
    return ov
