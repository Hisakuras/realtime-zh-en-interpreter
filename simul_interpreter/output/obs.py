from __future__ import annotations
import json
import queue
import threading
from flask import Flask, Response, render_template_string
from werkzeug.serving import make_server

OVERLAY = r"""<!doctype html><html><head><meta charset="utf-8">
<style>
 html,body{margin:0;padding:0;background:transparent;overflow:hidden}
 #zh{font:22px Arial,sans-serif;color:#ddd;text-shadow:2px 2px 3px #000;margin-bottom:6px}
 #en{font:38px Arial,sans-serif;color:#fff;text-shadow:2px 2px 5px #000}
 .box{position:absolute;bottom:24px;left:0;right:0;text-align:center}
</style></head><body><div class="box"><div id="zh"></div><div id="en"></div></div>
<script>
const es=new EventSource('/stream');
es.onmessage=e=>{const d=JSON.parse(e.data); if(d.zh!==undefined)document.getElementById('zh').innerText=d.zh; if(d.en!==undefined)document.getElementById('en').innerText=d.en;};
</script></body></html>"""

class OBSOverlay:
    def __init__(self, cfg, bus, log):
        self.cfg, self.log = cfg, log
        self.q: queue.Queue = queue.Queue(maxsize=64)
        self.app = Flask(__name__)
        self.app.add_url_rule("/overlay", "overlay", lambda: render_template_string(OVERLAY))
        self.app.add_url_rule("/stream", "stream", self._stream)
        self.app.add_url_rule("/health", "health", lambda: "ok")
        self.server = make_server(cfg.output.host, cfg.output.port, self.app, threaded=True)
        threading.Thread(target=self.server.serve_forever, daemon=True, name="obs-http").start()
        from ..events import Segment, Translation
        bus.subscribe(Segment, Translation, callback=self._on_event)

    def _on_event(self, event) -> None:
        from ..events import Segment, Translation
        if isinstance(event, Segment):
            d = {"zh": event.text, "en": "", "final": event.is_final}
        elif isinstance(event, Translation):
            d = {"zh": "", "en": event.text, "final": event.is_final}
        else:
            return
        if self.q.full():
            try: self.q.get_nowait()
            except queue.Empty: pass
        self.q.put(d)

    def _stream(self):
        def gen():
            while True:
                try:
                    d = self.q.get(timeout=10)
                    yield "data: " + json.dumps(d, ensure_ascii=False) + "\n\n"
                except queue.Empty:
                    yield ": ping\n\n"
        return Response(gen(), mimetype="text/event-stream",
                        headers={"Cache-Control": "no-cache", "Access-Control-Allow-Origin": "*"})

    def stop(self):
        self.server.shutdown()
