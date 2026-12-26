"""libcmol from Python, with ctypes only.  Build the library with `make shared`.

    model = Model("models/Qwen_Qwen3-0.6B-Q4_K_M.gguf")
    chat = model.chat("You are a helpful assistant.", tools=[...], think_limit=60)
    for kind, text in chat.send("What time is it?"):
        ...

Tools are only described here; running them is up to the caller.
"""
import ctypes as C
import json
import os
import sys
from pathlib import Path

TEXT, THINK, CALL = 1, 2, 3


class CmolError(RuntimeError):
    def __init__(self, code):
        self.code = code
        super().__init__(_lib.cmol_strerror(code).decode())


class _Config(C.Structure):
    _fields_ = [("max_ctx", C.c_int), ("max_sessions", C.c_int), ("prefill_chunk", C.c_int),
                ("log_fn", C.c_void_p), ("log_ud", C.c_void_p)]


class _Params(C.Structure):
    _fields_ = [("temperature", C.c_float), ("top_p", C.c_float), ("top_k", C.c_int),
                ("max_new_tokens", C.c_int), ("seed", C.c_uint),
                ("repeat_penalty", C.c_float), ("repeat_last_n", C.c_int)]


class _Piece(C.Structure):
    _fields_ = [("kind", C.c_int), ("token", C.c_int32), ("text", C.c_char_p)]


def _load_library():
    name = "libcmol.dylib" if sys.platform == "darwin" else "libcmol.so"
    default = Path(__file__).resolve().parents[2] / "build" / name
    lib = C.CDLL(os.environ.get("CMOL_LIBRARY", str(default)))
    ptr, i, s = C.c_void_p, C.c_int, C.c_char_p
    for fn, res, args in [
        ("cmol_strerror", s, [i]),
        ("cmol_load", ptr, [s, C.POINTER(_Config), C.POINTER(i)]),
        ("cmol_free", None, [ptr]),
        ("cmol_session_acquire", ptr, [ptr]),
        ("cmol_session_release", None, [ptr]),
        ("cmol_session_pos", i, [ptr]),
        ("cmol_chat_sizeof", C.c_size_t, []),
        ("cmol_chat_detect", ptr, [ptr]),
        ("cmol_chat_format_sizeof", C.c_size_t, []),
        ("cmol_chat_format_get", s, [ptr, s]),
        ("cmol_chat_format_set", i, [ptr, s, s]),
        ("cmol_chat_init", i, [ptr, ptr, ptr, ptr, s, C.c_size_t]),
        ("cmol_chat_system", i, [ptr, s, s]),
        ("cmol_chat_user", i, [ptr, s]),
        ("cmol_chat_tool_result", i, [ptr, s]),
        ("cmol_chat_pending", i, [ptr]),
        ("cmol_chat_think_limit", None, [ptr, i]),
        ("cmol_chat_begin", i, [ptr, C.POINTER(_Params)]),
        ("cmol_chat_step", i, [ptr, C.POINTER(_Piece)]),
        ("cmol_chat_rewind", i, [ptr, i]),
        ("cmol_chat_save_file", i, [ptr, s]),
        ("cmol_chat_load_file", i, [ptr, s]),
    ]:
        getattr(lib, fn).restype = res
        getattr(lib, fn).argtypes = args
    return lib


_lib = _load_library()


def _check(code):
    if code < 0:
        raise CmolError(code)
    return code


class Model:
    def __init__(self, path, max_ctx=2048, max_sessions=1):
        err = C.c_int()
        self._ptr = _lib.cmol_load(os.fsencode(path), _Config(max_ctx, max_sessions, 512, None, None), err)
        _check(err.value)

    def chat(self, system=None, tools=None, **options):
        return Chat(self, system, tools, **options)

    def format_text(self, field):
        """The model's own text for a field of cmol_chat_format_t; None if it has none."""
        text = _lib.cmol_chat_format_get(_lib.cmol_chat_detect(self._ptr), field.encode())
        return None if text is None else text.decode()

    def close(self):
        """Close the chats first."""
        if self._ptr:
            _lib.cmol_free(self._ptr)
            self._ptr = None


class Chat:
    def __init__(self, model, system=None, tools=None, think_limit=-1, max_tokens=256,
                 temperature=0.8, top_p=0.95, top_k=40, seed=0, repeat_penalty=1.0,
                 buffer_size=16384, format=None):
        """format: {field: text or None}, changes to the model's own chat format.
        The fields are those of cmol_chat_format_t in cmol_chat.h."""
        self.model = model
        self.params = _Params(temperature, top_p, top_k, max_tokens, seed, repeat_penalty, 64)
        self.tokens = 0
        self._format, self._format_texts = _custom_format(model, format) if format else (None, None)
        self._session = _lib.cmol_session_acquire(model._ptr)
        if not self._session:
            raise RuntimeError("all sessions are in use")
        self._buf = C.create_string_buffer(buffer_size)
        self._chat = C.create_string_buffer(_lib.cmol_chat_sizeof())
        _check(_lib.cmol_chat_init(self._chat, model._ptr, self._session, self._format,
                                   self._buf, buffer_size))
        self.think_limit(think_limit)
        described = "\n".join(json.dumps(t, ensure_ascii=False) for t in tools or [])
        _check(_lib.cmol_chat_system(self._chat, (system or "").encode(), described.encode()))

    def think_limit(self, n):
        _lib.cmol_chat_think_limit(self._chat, n)

    def user(self, text):
        _check(_lib.cmol_chat_user(self._chat, text.encode()))

    def tool_result(self, result):
        text = result if isinstance(result, str) else json.dumps(result, ensure_ascii=False)
        _check(_lib.cmol_chat_tool_result(self._chat, text.encode()))

    @property
    def pending(self):
        return bool(_lib.cmol_chat_pending(self._chat))

    def reply(self, max_tokens=None):
        """Yield (kind, text) for the queued messages.  CALL text is a complete call;
        TEXT and THINK are fragments.  self.tokens counts what was generated."""
        params = _Params.from_buffer_copy(self.params)
        if max_tokens is not None:
            params.max_new_tokens = max_tokens
        self.tokens = 0
        _check(_lib.cmol_chat_begin(self._chat, params))
        piece, partial = _Piece(), b""
        partial_kind = 0
        while _check(_lib.cmol_chat_step(self._chat, piece)):
            self.tokens += piece.token >= 0
            if not piece.kind:
                continue
            if partial and piece.kind != partial_kind:
                yield partial_kind, partial.decode(errors="replace")
                partial = b""
            data = partial + piece.text
            end = _complete_utf8(data)
            partial, partial_kind = data[end:], piece.kind
            if end:
                yield piece.kind, data[:end].decode(errors="replace")
        if partial:
            yield partial_kind, partial.decode(errors="replace")

    def send(self, text, **kw):
        self.user(text)
        return self.reply(**kw)

    def mark(self):
        """Read everything queued and return a position for rewind()."""
        for _ in self.reply(max_tokens=0):
            pass
        return _lib.cmol_session_pos(self._session)

    def rewind(self, mark):
        _check(_lib.cmol_chat_rewind(self._chat, mark))

    def save(self, path):
        """Write everything read so far to a file.  Queued messages: mark() reads them."""
        _check(_lib.cmol_chat_save_file(self._chat, os.fsencode(path)))

    def load(self, path):
        """Continue a saved conversation, and return a position for rewind().  The model
        must be the same.  On CmolError the chat is empty, without its system prompt."""
        _check(_lib.cmol_chat_load_file(self._chat, os.fsencode(path)))
        return _lib.cmol_session_pos(self._session)

    def close(self):
        if self._session:
            _lib.cmol_session_release(self._session)
            self._session = None


def _custom_format(model, changes):
    """The format, and the texts it points to: both must live as long as the chat."""
    size = _lib.cmol_chat_format_sizeof()
    fmt = C.create_string_buffer(size)
    detected = _lib.cmol_chat_detect(model._ptr)
    if detected:
        C.memmove(fmt, detected, size)
    texts = []
    for field, text in changes.items():
        texts.append(None if text is None else C.create_string_buffer(text.encode()))
        if _lib.cmol_chat_format_set(fmt, field.encode(), texts[-1]) < 0:
            raise ValueError(f"chat format: no field {field!r}, or its text is not allowed")
    return fmt, texts


def _complete_utf8(data):
    """Length of data without a character that is still missing bytes at the end."""
    for back in range(1, min(4, len(data)) + 1):
        byte = data[-back]
        if byte & 0xC0 == 0x80:
            continue
        need = 4 if byte >= 0xF0 else 3 if byte >= 0xE0 else 2 if byte >= 0xC0 else 1
        return len(data) - back if need > back else len(data)
    return len(data)
