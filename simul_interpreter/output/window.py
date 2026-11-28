from __future__ import annotations
import asyncio
import threading
from ..events import Segment, Translation

class TkWindow:
    """可选本机字幕窗（Tk 必须在独立线程创建）。"""
    def __init__(self, bus):
        q = bus.subscribe(Segment, Translation)
        threading.Thread(target=self._main, args=(q,), daemon=True).start()

    def _main(self, q):
        import tkinter as tk
        root = tk.Tk()
        root.title("Simul-Interpreter")
        root.geometry("900x130")
        label = tk.Label(root, text="", font=("Arial", 24), bg="black", fg="white", wraplength=880)
        label.pack(fill="both", expand=True)
        def poll():
            try:
                while not q.empty():
                    e = q.get_nowait()
                    if hasattr(e, "text") and e.text:
                        label.config(text=e.text)
            except Exception:
                pass
            root.after(100, poll)
        root.after(100, poll)
        root.mainloop()
