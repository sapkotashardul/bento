"""Framing and grants. Channel-key establishment/attestation is separate."""
import base64
import hashlib
import hmac
import json
import secrets
import struct
import threading
import time

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM


class ProtocolError(Exception):
    pass


class FrameCodec:
    """Use separate keys per direction; new session -> new keys and counters."""
    header=struct.Struct(">BQ")
    content=struct.Struct(">BI")

    def __init__(self,key,context,frame_bytes=4096):
        self.aead=AESGCM(key)
        self.context=context
        self.frame_bytes=frame_bytes
        self.max_payload=frame_bytes-self.header.size-12-16-self.content.size
        if self.max_payload<1: raise ValueError("frame_size")
        self.sent=0
        self.received=-1
        self.lock=threading.Lock()

    def seal(self,payload=b"",dummy=False):
        if type(payload) is not bytes or len(payload)>self.max_payload or (dummy and payload):
            raise ProtocolError("payload_size")
        with self.lock:
            header=self.header.pack(1,self.sent)
            self.sent+=1
            nonce=secrets.token_bytes(12)
            plain=self.content.pack(int(dummy),len(payload))+payload.ljust(self.max_payload,b"\0")
            return header+nonce+self.aead.encrypt(nonce,plain,self.context+header)

    def open(self,frame):
        if len(frame)!=self.frame_bytes: raise ProtocolError("frame_size")
        with self.lock:
            header=frame[:self.header.size]
            version,sequence=self.header.unpack(header)
            if version!=1 or sequence<=self.received: raise ProtocolError("frame_sequence")
            nonce=frame[self.header.size:self.header.size+12]
            try: plain=self.aead.decrypt(nonce,frame[self.header.size+12:],self.context+header)
            except InvalidTag as exc: raise ProtocolError("frame_authentication") from exc
            dummy,size=self.content.unpack_from(plain)
            if dummy not in (0,1) or size>self.max_payload or (dummy and size):
                raise ProtocolError("frame_format")
            self.received=sequence
            return None if dummy else plain[self.content.size:self.content.size+size]


def _b64(value): return base64.urlsafe_b64encode(value).decode().rstrip("=")
def _unb64(value): return base64.urlsafe_b64decode(value+"="*((-len(value))%4))


class GrantAuthority:
    """Builder owns this HMAC key; ranker forwards grants and cannot mint them."""
    def __init__(self,key=None,clock=time.time):
        self.key=key or secrets.token_bytes(32)
        self.clock=clock
        self.revoked=set()

    def issue(self,user,app,view,ttl=3600):
        if not all(type(x) is str and x for x in (user,app,view)) or not 0<ttl<=86400:
            raise ValueError("grant_fields")
        claim={"v":1,"user":user,"app":app,"view":view,"operation":"rank",
               "expires":int(self.clock())+ttl,"grant_id":secrets.token_hex(16)}
        body=json.dumps(claim,sort_keys=True,separators=(",",":")).encode()
        return _b64(body)+"."+_b64(hmac.digest(self.key,body,"sha256"))

    def verify(self,token,*,app,user=None,view=None):
        try:
            if type(token) is not str or len(token)>4096: raise ValueError()
            raw,tag=map(_unb64,token.split("."))
            if not hmac.compare_digest(tag,hmac.digest(self.key,raw,"sha256")): raise ValueError()
            claim=json.loads(raw)
            if (claim["v"]!=1 or claim["operation"]!="rank" or claim["expires"]<=self.clock()
                or claim["app"]!=app or claim["grant_id"] in self.revoked
                or (user is not None and claim["user"]!=user)
                or (view is not None and claim["view"]!=view)):
                raise ValueError()
            return claim
        except (ValueError,KeyError,TypeError) as exc:
            raise ProtocolError("unauthorized") from exc

