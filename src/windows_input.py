"""手动启动的局域网键鼠状态桥：HMAC、时钟/序号检查、过期即松开，不记录输入历史。"""
from __future__ import annotations
import hashlib, hmac, ipaddress, json, re, secrets, socket, threading, time, zipfile
from pathlib import Path

WINDOWS_MOUSE = {"mouse.left", "mouse.right", "mouse.middle", "mouse.back", "mouse.forward"}

def canonical(session, seq, ts, keys):
    return (session + "\n" + str(seq) + "\n" + str(ts) + "\n" + ",".join(sorted(keys))).encode("ascii")

def packet(token, session, seq, keys, ts=None):
    ts = int(time.time()*1000) if ts is None else ts
    keys = sorted(keys)
    return json.dumps({"v":1,"session":session,"seq":seq,"ts":ts,"keys":keys,
                       "mac":hmac.new(token.encode(),canonical(session,seq,ts,keys),hashlib.sha256).hexdigest()},separators=(",",":")).encode()

class RemoteKeys:
    name = "windows"
    def __init__(self, cfg):
        self.token = str(cfg.get("token", ""))
        if not re.fullmatch(r"[0-9a-f]{64}",self.token): raise ValueError("请先生成 Windows 输入桥配对配置")
        self.timeout = float(cfg.get("stale_ms",250))/1000
        if not .08 <= self.timeout <= 1: raise ValueError("输入过期阈值必须为 80–1000 毫秒")
        host = str(cfg.get("bind","0.0.0.0")); port=int(cfg.get("port",39741))
        ipaddress.IPv4Address(host)
        if not 0 <= port <= 65535: raise ValueError("无效 UDP 端口")
        self.sock=socket.socket(socket.AF_INET,socket.SOCK_DGRAM)
        try:self.sock.bind((host,port));self.sock.settimeout(.05)
        except Exception:self.sock.close();raise
        self.port=self.sock.getsockname()[1];self._lock=threading.RLock();self._stop=threading.Event()
        self._keys=frozenset();self._last=0.;self._peer=None;self._sessions={};self._current=None
        self.accepted=0;self.rejected=0
        self.thread=threading.Thread(target=self._loop,daemon=True,name="WindowsInputBridge");self.thread.start()
    def ingest(self, raw, peer=("127.0.0.1",0)):
        from .keys import MAC_KEYCODES
        try:
            if len(raw)>4096: raise ValueError()
            doc=json.loads(raw)
            if not isinstance(doc,dict) or set(doc)!={"v","session","seq","ts","keys","mac"} or doc["v"]!=1:raise ValueError()
            session,seq,ts,keys,signature=(doc[k] for k in ("session","seq","ts","keys","mac"))
            if not isinstance(session,str) or not re.fullmatch(r"[0-9a-f]{32}",session):raise ValueError()
            if type(seq) is not int or not 0<=seq<10**15 or type(ts) is not int or abs(time.time()*1000-ts)>5000:raise ValueError()
            if not isinstance(keys,list) or len(keys)>96 or any(not isinstance(k,str) for k in keys) or len(set(keys))!=len(keys):raise ValueError()
            if any(k not in MAC_KEYCODES and k not in WINDOWS_MOUSE for k in keys):raise ValueError()
            expected=hmac.new(self.token.encode(),canonical(session,seq,ts,keys),hashlib.sha256).hexdigest()
            if not isinstance(signature,str) or not hmac.compare_digest(expected,signature):raise ValueError()
            with self._lock:
                now=time.monotonic()
                if seq<=self._sessions.get(session,-1):raise ValueError()
                if self._current and session!=self._current and now-self._last<self.timeout:raise ValueError()
                if self._current==session and self._peer and peer!=self._peer and now-self._last<self.timeout:raise ValueError()
                if session not in self._sessions and len(self._sessions)>=128:raise ValueError()
                self._sessions[session]=seq;self._current=session;self._last=now;self._peer=peer;self._keys=frozenset(keys);self.accepted+=1
            return True
        except Exception:
            with self._lock:self.rejected+=1
            return False
    def _loop(self):
        while not self._stop.is_set():
            try:raw,peer=self.sock.recvfrom(4097)
            except socket.timeout:continue
            except OSError:break
            self.ingest(raw,peer)
    def pressed(self,key):
        with self._lock:return not self._stop.is_set() and time.monotonic()-self._last<=self.timeout and key in self._keys
    def snapshot(self):
        with self._lock:
            age=(time.monotonic()-self._last)*1000 if self._last else None
            connected=not self._stop.is_set() and age is not None and age<=self.timeout*1000
            return {"connected":connected,"age_ms":round(age,1) if age is not None else None,"keys":sorted(self._keys) if connected else [],
                    "peer":self._peer[0] if self._peer else None,"port":self.port,"accepted":self.accepted,"rejected":self.rejected}
    def close(self):
        self._stop.set();self.sock.close();self.thread.join(timeout=.3)
        with self._lock:self._keys=frozenset()

_hubs={};_hub_lock=threading.RLock()
class RemoteHandle:
    name="windows"
    def __init__(self,key,server):self.key=key;self.server=server;self.closed=False
    def pressed(self,key):return False if self.closed else self.server.pressed(key)
    def snapshot(self):return self.server.snapshot()
    def close(self):
        with _hub_lock:
            if self.closed:return
            self.closed=True;entry=_hubs[self.key];entry[1]-=1
            if entry[1]==0:self.server.close();del _hubs[self.key]

def acquire_remote(cfg):
    cfg=dict(cfg or {});key=(cfg.get("bind","0.0.0.0"),int(cfg.get("port",39741)),cfg.get("token",""),int(cfg.get("stale_ms",250)))
    with _hub_lock:
        if key not in _hubs:_hubs[key]=[RemoteKeys(cfg),0]
        _hubs[key][1]+=1
        return RemoteHandle(key,_hubs[key][0])

def local_address():
    try:
        addresses=socket.gethostbyname_ex(socket.gethostname())[2]
        return next(a for a in addresses if not a.startswith("127."))
    except Exception:return ""

def export_pairing(path,host,cfg):
    from .runtime import resource_root
    address=ipaddress.IPv4Address(host)
    if address.is_loopback or address.is_unspecified:raise ValueError("请填写 Windows 可访问的 Mac 局域网 IPv4 地址")
    token=str(cfg.get("token",""))
    if not re.fullmatch(r"[0-9a-f]{64}",token):raise ValueError("请先生成配对密钥")
    scripts=resource_root()/"windows"
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(path,"w",zipfile.ZIP_DEFLATED) as z:
        for name in ("Windows输入桥.ps1","启动Windows输入桥.cmd","使用说明.txt"):z.write(scripts/name,name)
        z.writestr("连接配置.json",json.dumps({"host":str(address),"port":int(cfg.get("port",39741)),"token":token},ensure_ascii=False,indent=2))
    path.chmod(0o600)
    with zipfile.ZipFile(path) as z:
        if z.testzip() is not None:raise RuntimeError("输入桥压缩包校验失败")
    return path
