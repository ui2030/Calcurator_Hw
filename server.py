# server.py — CAP/PIC 안정판 (시그니처 호환 + 조용한 실패 처리)
import argparse, asyncio, base64, json, os, re, signal, struct, sys, tempfile, time, subprocess, math

HEADER = struct.Struct('>I')
MAX_FRAME = 1_048_576
SPACE_RE = re.compile(r'\s+')
SAFE_RE  = re.compile(r'^[0-9+\-*/().^]+$')

def pack(obj: dict) -> bytes:
    b = json.dumps(obj, ensure_ascii=False).encode('utf-8')
    if len(b) > MAX_FRAME: raise ValueError("frame too large")
    return HEADER.pack(len(b)) + b

async def read_frame(r: asyncio.StreamReader) -> dict:
    hdr = await r.readexactly(4)
    (n,) = HEADER.unpack(hdr)
    if n <= 0 or n > MAX_FRAME: raise ValueError(f"invalid length: {n}")
    body = await r.readexactly(n)
    return json.loads(body.decode('utf-8'))

def ok(payload: dict) -> dict:
    payload.setdefault("ok", True)
    payload.setdefault("server_ts", int(time.time()*1000))
    return payload

def err(msg: str) -> dict:
    return {"ok": False, "error": msg, "server_ts": int(time.time()*1000)}

# ───────── Tesseract 사용 ─────────
def run_tess_line(tess_path: str, img_path: str, *, psm="7", whitelist=None) -> str:
    cmd = [tess_path, img_path, "stdout", "--oem", "1", "--psm", str(psm),
           "-c", "preserve_interword_spaces=1",
           "-c", "classify_bln_numeric_mode=1"]
    if whitelist:
        cmd += ["-c", f"tessedit_char_whitelist={whitelist}"]
    out = subprocess.check_output(cmd, stderr=subprocess.STDOUT)
    return out.decode("utf-8", errors="ignore")

def ocr_from_base64(tess_path: str, image_b64: str, **kwargs) -> str:
    """Base64 → Tesseract OCR. 여분 인자(**kwargs)는 무시(호환용)."""
    psm = kwargs.get("psm", "7")
    whitelist = kwargs.get("whitelist", None)
    raw = base64.b64decode(image_b64, validate=True)
    with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as f:
        f.write(raw); path = f.name
    try:
        txt = run_tess_line(tess_path, path, psm=psm, whitelist=whitelist)
        return SPACE_RE.sub(" ", txt).strip()
    finally:
        try: os.remove(path)
        except: pass

# ───────── 계산(선택) ─────────
def normalize_expr(s: str) -> str:
    s = (s or "").strip()
    if '=' in s: s = s.split('=')[0]
    s = s.replace('×','*').replace('x','*').replace('X','*').replace('÷','/')
    s = s.replace('—','-').replace('–','-').replace('−','-').replace('^','**')
    s = SPACE_RE.sub('', s)
    s = re.sub(r'[^0-9+\-*/().^]', '', s)
    while s and (s.endswith(('**',)) or s[-1] in '+-*/.'):
        s = s[:-2] if s.endswith('**') else s[:-1]
    if s.startswith(('+','*','/')): s = '0'+s
    if s.startswith('.'): s = '0'+s
    return s

def safe_eval(expr: str) -> float:
    if not expr: raise ValueError("empty expression")
    if not SAFE_RE.match(expr): raise ValueError("unsupported characters")
    return eval(expr, {"__builtins__": {}, "sqrt": math.sqrt}, {})

# ───────── 핸들러 ─────────
async def handle(r: asyncio.StreamReader, w: asyncio.StreamWriter, tess_path: str):
    peer = w.get_extra_info("peername")
    print(f"[ACCEPT] {peer}")
    try:
        while True:
            try:
                req = await read_frame(r)
            except asyncio.IncompleteReadError:
                print(f"[DISCONNECT] {peer}: client closed"); break
            except Exception as e:
                print(f"[BADFRAME] {peer}: {e}"); break

            t0 = time.time()
            typ = req.get("type"); payload = req.get("payload") or {}
            print(f"[RX] {peer}: {typ}")

            if typ == "capture_ocr":
                try:
                    img_b64 = payload.get("image_b64", "")
                    text = ocr_from_base64(
                        tess_path, img_b64,
                        psm="7",
                        whitelist="0123456789+-*/().^=xX×÷"
                    )
                    resp = ok({"type":"ocr_result", "text": text})
                except Exception as e:
                    print(f"[ERR][capture_ocr] {e}")
                    # 조용하게 빈 문자열 반환(앱 토스트 줄이기)
                    resp = ok({"type":"ocr_result", "text": ""})

            elif typ == "pic_calc":
                try:
                    img_b64 = payload.get("image_b64", "")
                    raw = ocr_from_base64(
                        tess_path, img_b64,
                        psm="7",
                        whitelist="0123456789+-*/().^=xX×÷"
                    )
                    expr_disp = raw.replace('*','×').replace('/','÷')
                    expr_eval = normalize_expr(raw)
                    val = safe_eval(expr_eval)
                    resp = ok({"type":"calc_result","expr_display":expr_disp,"expr_eval":expr_eval,"value":val})
                except Exception as e:
                    resp = err(f"CALC failed: {e}")

            else:
                resp = err("unknown type")

            w.write(pack(resp)); await w.drain()
            dt = (time.time()-t0)*1000
            print(f"[TX] {peer}: {resp.get('type')} ok={resp.get('ok')} ({dt:.1f}ms)")
            if not resp.get("ok", True):
                print(f"    error={resp.get('error')}")

    except Exception as e:
        print(f"[ERROR] {peer}: {e}")
    finally:
        try: w.close(); await w.wait_closed()
        except: pass
        print(f"[CLOSE] {peer}")

# ───────── 부트 스트랩 ─────────
async def run_server(host: str, port: int, tess: str):
    srv = await asyncio.start_server(lambda r,w: handle(r,w,tess), host, port)
    addrs = ", ".join(str(s.getsockname()) for s in srv.sockets or [])
    print(f"[LISTEN] {addrs} | Tesseract={tess}")
    stop = asyncio.Event(); loop = asyncio.get_running_loop()
    def _sig(): stop.set()
    for sig in (getattr(signal,"SIGINT",None), getattr(signal,"SIGTERM",None)):
        if sig:
            try: loop.add_signal_handler(sig, _sig)
            except NotImplementedError: pass
    async with srv:
        await stop.wait()
        srv.close(); await srv.wait_closed()
    print("[SHUTDOWN]")

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=5555)
    ap.add_argument("--tesseract", default=r"C:\tesseract\tesseract.exe")
    return ap.parse_args()

def main():
    a = parse_args()
    if not os.path.exists(a.tesseract):
        print(f"[FATAL] Tesseract not found: {a.tesseract}"); sys.exit(1)
    asyncio.run(run_server(a.host, a.port, a.tesseract))

if __name__ == "__main__":
    main()