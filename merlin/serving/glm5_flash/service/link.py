"""Frontend <-> replica-leader channel: length-prefixed pickle frames over an inherited AF_UNIX socketpair.

Frontend -> leader: ("add", rid, prompt_ids, max_tokens, ignore_eos) | ("cancel", rid) | ("stop",)
Leader -> frontend: ("warm", done, total, label, seconds) | ("ready", info) | ("tok", [(rid, token, finish), ...]) |
                    ("freed", [rid, ...]) | ("stats", dict) | ("error", stage, message)
"""

from __future__ import annotations

import pickle
import select
import socket
import struct

_HDR = struct.Struct("!I")


def frame(obj) -> bytes:
    data = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    return _HDR.pack(len(data)) + data


class FrameBuffer:
    """Incremental frame decoder."""

    def __init__(self):
        self.buf = bytearray()

    def feed(self, data: bytes) -> list:
        self.buf += data
        out = []
        while len(self.buf) >= _HDR.size:
            (n,) = _HDR.unpack_from(self.buf)
            if len(self.buf) < _HDR.size + n:
                break
            out.append(pickle.loads(bytes(self.buf[_HDR.size:_HDR.size + n])))
            del self.buf[:_HDR.size + n]
        return out


class LeaderLink:
    """The leader rank's blocking end of the channel."""

    def __init__(self, fd: int):
        self.sock = socket.socket(fileno=fd)
        self.sock.setblocking(True)
        self.rx = FrameBuffer()
        self.closed = False

    def send(self, obj) -> None:
        if not self.closed:
            try:
                self.sock.sendall(frame(obj))
            except OSError:
                self.closed = True

    def recv(self, timeout: float) -> list:
        """Every complete message available within `timeout` seconds (0 = poll). Returns [("stop",)] once the
        frontend has closed its end."""
        if self.closed:
            return [("stop",)]
        out = []
        wait = max(0.0, timeout)
        while True:
            ready, _, _ = select.select([self.sock], [], [], wait)
            if not ready:
                return out
            try:
                data = self.sock.recv(1 << 20)
            except OSError:
                data = b""
            if not data:
                self.closed = True
                return out + [("stop",)]
            out += self.rx.feed(data)
            if out:
                wait = 0.0  # drain what is already buffered, then return
