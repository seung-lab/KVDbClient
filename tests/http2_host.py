"""
A host that speaks just enough HTTP/2 to misbehave at any point of a call.

A script tells what it does with each call. It reads no header of a request, as it knows
none of their compression: a call is told by its message, which comes as it is.
"""

import socket
import ssl
import struct
import threading
import time
import typing
from datetime import datetime, timedelta, timezone

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID

PREFACE = b"PRI * HTTP/2.0\r\n\r\nSM\r\n\r\n"
DATA, HEADERS, RST_STREAM, SETTINGS, PING, GOAWAY, WINDOW_UPDATE = 0, 1, 3, 4, 6, 7, 8
END_STREAM, ACK, END_HEADERS = 1, 1, 4
#: The setting that tells how many bytes a call may be sent before more is allowed.
FIRST_WINDOW = 4


def frame(kind: int, flags: int, stream: int, payload: bytes = b"") -> bytes:
    """One frame."""
    head = struct.pack(">I", len(payload))[1:] + bytes([kind, flags])
    return head + struct.pack(">I", stream) + payload


def _text(value: str) -> bytes:
    """A string of a header, not compressed: its length by HPACK's 7-bit prefix."""
    value = value.encode()
    if len(value) < 127:
        return bytes([len(value)]) + value
    left, size = len(value) - 127, bytearray([127])
    while left > 127:
        size.append(left % 128 + 128)
        left //= 128
    return bytes([*size, left]) + value


def headers(stream: int, pairs: dict[str, str], end: bool = False) -> bytes:
    """The headers `pairs`, none of them compressed."""
    block = b"".join(b"\0" + _text(name) + _text(pairs[name]) for name in pairs)
    return frame(HEADERS, END_HEADERS | (END_STREAM if end else 0), stream, block)


def data(stream: int, payload: bytes, end: bool = False) -> bytes:
    """`payload` in as many frames as it takes."""
    parts = [payload[at : at + 16384] for at in range(0, len(payload), 16384)] or [b""]
    flags = [0] * (len(parts) - 1) + [END_STREAM if end else 0]
    return b"".join(frame(DATA, *one) for one in zip(flags, [stream] * 99999, parts))


def message(body: bytes) -> bytes:
    """`body` as gRPC sends a message."""
    return b"\0" + struct.pack(">I", len(body)) + body


def reset(stream: int, error: int) -> bytes:
    """The end of one call, by an HTTP/2 error."""
    return frame(RST_STREAM, 0, stream, struct.pack(">I", error))


def goaway(last: int, error: int = 0) -> bytes:
    """The end of a connection, `last` the last call the host acts on."""
    return frame(GOAWAY, 0, 0, struct.pack(">II", last, error))


OPENING = {":status": "200", "content-type": "application/grpc"}


def answer(stream: int, *bodies: bytes, status: int = 0, said: str = "") -> bytes:
    """A whole answer: a message for each of `bodies`, then the status."""
    ending = {"grpc-status": str(status)}
    if said:
        ending["grpc-message"] = said
    given = b"".join(message(body) for body in bodies)
    return (
        headers(stream, OPENING)
        + (data(stream, given) if bodies else b"")
        + headers(stream, ending, end=True)
    )


def slowly(asked: "Asked", count: int, every: float) -> None:
    """Answers `asked` with the messages `0`, `1` and so on, `count` of them, one each
    `every` seconds, by a thread of its own."""

    def send() -> None:
        try:
            asked.send(headers(asked.stream, OPENING))
            for at in range(count):
                asked.send(data(asked.stream, message(b"%d" % at)))
                time.sleep(every)
            asked.send(headers(asked.stream, {"grpc-status": "0"}, end=True))
        except OSError:
            pass  # the connection has ended

    threading.Thread(target=send, daemon=True).start()


def as_let(asked: "Asked", *bodies: bytes) -> None:
    """Answers `asked` with a message for each of `bodies`, sending no more than its client
    has given room for, by a thread of its own."""

    def send() -> None:
        try:
            asked.send(headers(asked.stream, OPENING))
            for body in bodies:
                left = memoryview(message(body))
                while left:
                    size = asked.room.take(asked.stream, min(len(left), 16384))
                    asked.send(frame(DATA, 0, asked.stream, bytes(left[:size])))
                    left = left[size:]
            asked.send(headers(asked.stream, {"grpc-status": "0"}, end=True))
        except (OSError, TimeoutError):
            pass  # the connection has ended, or its client gives no room any more

    threading.Thread(target=send, daemon=True).start()


class Room:
    """How many bytes a client lets its host send: for a connection, and for each call."""

    def __init__(self) -> None:
        self._changed = threading.Condition()
        self._whole, self._first = 65535, 65535
        self._each: dict[int, int] = {}
        #: The bytes sent so far.
        self.sent = 0

    def begin_with(self, size: int) -> None:
        """What each call has from the start, those begun already too."""
        with self._changed:
            for stream in self._each:
                self._each[stream] += size - self._first
            self._first = size
            self._changed.notify_all()

    def add(self, stream: int, size: int) -> None:
        """Room for `size` bytes more: of a call, or with 0 for `stream` of them all."""
        with self._changed:
            if stream:
                self._each[stream] = self._each.get(stream, self._first) + size
            else:
                self._whole += size
            self._changed.notify_all()

    def take(self, stream: int, most: int) -> int:
        """How many of `most` bytes there is room for, waited for until there is some."""

        def room() -> int:
            return min(self._whole, self._each.setdefault(stream, self._first))

        with self._changed:
            if not self._changed.wait_for(lambda: room() > 0, 10):
                raise TimeoutError
            size = min(most, room())
            self._whole -= size
            self._each[stream] -= size
            self.sent += size
            return size


class Link:
    """A connection, over which what each thread sends goes out in one piece: a frame of
    another between two parts of one would end it."""

    def __init__(self, link: socket.socket) -> None:
        self._link, self._sending = link, threading.Lock()

    def encrypt(self, shown: ssl.SSLContext) -> None:
        """Have the client meet the host that `shown` tells of, and hide the rest."""
        self._link = shown.wrap_socket(self._link, server_side=True)

    def sendall(self, frames: bytes) -> None:
        with self._sending:
            self._link.sendall(frames)

    def __getattr__(self, name: str):
        return getattr(self._link, name)


class Asked(typing.NamedTuple):
    """A call that has come whole."""

    host: "Host"
    #: Which connection it came on and which of all calls it is, both counted from 1.
    connection: int
    number: int
    stream: int
    #: Its message, or None for a plain GET.
    body: bytes | None
    link: Link
    room: Room

    def send(self, frames: bytes) -> None:
        self.link.sendall(frames)

    def close(self) -> None:
        """End the connection with no word."""
        self.link.shutdown(socket.SHUT_RDWR)


class Host:
    """
    A host on a free port of this machine that does with each call what `script` says.
    On its first `deaf` connections it says nothing else: no settings, no answer to a
    PING, no more room. Once it hears again it gives back the room it kept meanwhile.
    """

    def __init__(
        self,
        script: typing.Callable[[Asked], None],
        *,
        tls: ssl.SSLContext | None = None,
        deaf: int = 0,
    ) -> None:
        self._script, self._tls, self.deaf = script, tls, deaf
        #: Each call that came whole, in order.
        self.asked: list[Asked] = []
        #: The streams of the calls that were given up, in order.
        self.dropped: list[int] = []
        #: Every connection made, those that ended too.
        self.links: list[Link] = []
        self._lock = threading.Lock()
        self._listener = socket.create_server(("127.0.0.1", 0))
        self.port = self._listener.getsockname()[1]
        threading.Thread(target=self._accept, daemon=True).start()

    @property
    def origin(self) -> str:
        return f"{'https' if self._tls else 'http'}://localhost:{self.port}"

    def __enter__(self) -> "Host":
        return self

    def __exit__(self, *raised) -> None:
        # What waits on it would keep it open.
        self._listener.shutdown(socket.SHUT_RDWR)
        self._listener.close()
        for link in self.links:
            link.close()

    def _accept(self) -> None:
        while True:
            try:
                link, _ = self._listener.accept()
            except OSError:
                return
            link.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            link = Link(link)
            self.links.append(link)
            at = len(self.links)
            threading.Thread(target=self._serve, args=(link, at), daemon=True).start()

    def _serve(self, link: Link, at: int) -> None:
        try:
            if self._tls is not None:
                link.encrypt(self._tls)
            self._talk(link, at)
        except (OSError, EOFError):
            pass

    def _talk(self, link: Link, at: int) -> None:
        held = _Reader(link)
        if held.take(len(PREFACE)) != PREFACE:
            return
        if at > self.deaf:
            link.sendall(frame(SETTINGS, 0, 0))
        bodies: dict[int, bytes | None] = {}
        given, kept = Room(), 0
        while True:
            head = held.take(9)
            if kept and at > self.deaf:
                link.sendall(frame(WINDOW_UPDATE, 0, 0, struct.pack(">I", kept)))
                kept = 0
            size, kind, flags = int.from_bytes(head[:3]), head[3], head[4]
            stream, payload = int.from_bytes(head[5:]), held.take(size)
            if kind == SETTINGS and not flags & ACK:
                for name, value in struct.iter_unpack(">HI", payload):
                    if name == FIRST_WINDOW:
                        given.begin_with(value)
                if at > self.deaf:
                    link.sendall(frame(SETTINGS, ACK, 0))
            elif kind == WINDOW_UPDATE:
                given.add(stream, int.from_bytes(payload))
            elif kind == PING and not flags & ACK and at > self.deaf:
                link.sendall(frame(PING, ACK, 0, payload))
            elif kind == RST_STREAM:
                self.dropped.append(stream)
            elif kind == HEADERS:
                bodies[stream] = None
            elif kind == DATA:
                bodies[stream] = (bodies[stream] or b"") + payload
                room = struct.pack(">I", size)
                if at <= self.deaf:
                    kept += size
                elif size:
                    link.sendall(
                        frame(WINDOW_UPDATE, 0, 0, room)
                        + frame(WINDOW_UPDATE, 0, stream, room)
                    )
            if kind in (HEADERS, DATA) and flags & END_STREAM:
                body = bodies.pop(stream)
                body = None if body is None else body[5:]
                with self._lock:
                    number = len(self.asked) + 1
                    asked = Asked(self, at, number, stream, body, link, given)
                    self.asked.append(asked)
                self._script(asked)


class _Reader:
    """What comes over a connection, by so many bytes."""

    def __init__(self, link: Link) -> None:
        self._link, self._held = link, b""

    def take(self, size: int) -> bytes:
        while len(self._held) < size:
            more = self._link.recv(65536)
            if not more:
                raise EOFError
            self._held += more
        given, self._held = self._held[:size], self._held[size:]
        return given


class Authority(typing.NamedTuple):
    """Who vouches for the hosts of a test: `path` a file with its certificate."""

    path: str
    certificate: x509.Certificate
    key: ec.EllipticCurvePrivateKey

    @classmethod
    def of(cls, folder) -> "Authority":
        """One of its own, in `folder`."""
        key = ec.generate_private_key(ec.SECP256R1())
        certificate = _certificate("a test", key, None)
        path = folder / f"authority-{certificate.serial_number}.pem"
        path.write_bytes(certificate.public_bytes(serialization.Encoding.PEM))
        return cls(str(path), certificate, key)

    def tls(self, folder, *, name: str = "localhost", spoken=("h2",)) -> ssl.SSLContext:
        """What a host named `name` shows, vouched for by this authority, and the
        protocols it speaks."""
        key = ec.generate_private_key(ec.SECP256R1())
        certificate = _certificate(name, key, self)
        path = folder / f"host-{certificate.serial_number}.pem"
        secret = key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
        path.write_bytes(certificate.public_bytes(serialization.Encoding.PEM) + secret)
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.load_cert_chain(path)
        if spoken:
            context.set_alpn_protocols(list(spoken))
        return context


def _certificate(name: str, key, by: Authority | None) -> x509.Certificate:
    """A certificate of `name` for a day, vouched for by `by`, or by itself."""
    subject = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, name)])
    now = datetime.now(timezone.utc)
    return (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(subject if by is None else by.certificate.subject)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(hours=1))
        .not_valid_after(now + timedelta(days=1))
        .add_extension(x509.BasicConstraints(by is None, None), critical=True)
        .add_extension(
            x509.SubjectAlternativeName([x509.DNSName(name)]), critical=False
        )
        .sign(key if by is None else by.key, hashes.SHA256())
    )
