"""Read-only local dashboard, no third-party services or remote command execution."""
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
import argparse,json,re
from urllib.parse import urlsplit,parse_qs

ROOT=Path(__file__).resolve().parent
def read_json(path,default):
    try:
        if path.is_symlink() or path.stat().st_size>5_000_000:return default
        return json.loads(path.read_text())
    except (OSError,ValueError):return default

def campaigns(root):
    return sorted([p.name for p in root.iterdir() if p.is_dir() and not p.is_symlink() and re.fullmatch(r"\d{8}-\d{6}-\d+",p.name)],reverse=True) if root.exists() else []

def snapshot(root,name):
    if name not in campaigns(root):raise ValueError("Unknown campaign")
    path=root/name
    history=read_json(path/"history.json",[])
    current={}
    for t in path.glob("trial-*"):
        if not t.is_dir() or t.is_symlink():continue
        r=read_json(t/"state.json",{})
        if isinstance(r,dict) and type(r.get("trial")) is int:current[r["trial"]]=r
    for r in history:
        if isinstance(r,dict) and type(r.get("trial")) is int:current.setdefault(r["trial"],r)
    cpu_mode=read_json(path/"config.json",{}).get("cpu_only") is True
    def safe(r):
        if not isinstance(r,dict):return None
        n=r.get("cpu" if cpu_mode else "npu") or {}
        b=r.get("budget") or {}
        return {"trial":r.get("trial"),"status":r.get("status"),"design":r.get("design"),"gops":b.get("gops_per_frame"),"tops":b.get("required_tops_at_fps"),"p95":n.get("p95_ms"),"p99":n.get("p99_ms"),"iou":n.get("score"),"evaluation":n.get("evaluation"),"precision":n.get("precision"),"eligible":False if cpu_mode else n.get("eligible")}
    return {"campaign":name,"mode":"cpu_debug" if cpu_mode else "npu","trials":[safe(current[k]) for k in sorted(current)],"best":safe(read_json(path/"best.json",None)) if not cpu_mode else None,"cpu_debug_best":safe(read_json(path/"cpu_debug_best.json",None)) if cpu_mode else None}

def serve(root,port=8765):
    root=Path(root).resolve()
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            parsed=urlsplit(self.path)
            try:
                if parsed.path=="/":
                    data=(ROOT/"dashboard.html").read_bytes();ct="text/html; charset=utf-8"
                elif parsed.path=="/api/campaigns":
                    data=json.dumps(campaigns(root)).encode();ct="application/json"
                elif parsed.path=="/api/state":
                    name=parse_qs(parsed.query).get("campaign",[""])[0]
                    data=json.dumps(snapshot(root,name),ensure_ascii=False,allow_nan=False).encode();ct="application/json; charset=utf-8"
                else:self.send_error(404);return
            except (ValueError,OSError):self.send_error(404);return
            self.send_response(200);self.send_header("Content-Type",ct);self.send_header("Content-Length",str(len(data)))
            self.send_header("Cache-Control","no-store");self.send_header("X-Content-Type-Options","nosniff")
            self.send_header("Content-Security-Policy","default-src 'self'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; connect-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'")
            self.end_headers();self.wfile.write(data)
    return ThreadingHTTPServer(("127.0.0.1",port),Handler)

def cli():
    p=argparse.ArgumentParser();p.add_argument("--root",default="campaigns");p.add_argument("--port",type=int,default=8765);a=p.parse_args()
    server=serve(a.root,a.port);print(f"http://127.0.0.1:{server.server_port}",flush=True)
    try:server.serve_forever()
    except KeyboardInterrupt:pass
    finally:server.server_close()
if __name__=="__main__":cli()
