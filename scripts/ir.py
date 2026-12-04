"""Graph IR: one op list per function, printed as MIL 1.3 + MILBlob v2 and executed in NumPy (FP32 or FP16-rounded).
The functions of a program share one weight file, in which equal constants are stored once."""

import hashlib
import struct

import numpy as np


class Var:
    __slots__ = ("name", "shape")

    def __init__(self, name, shape):
        self.name, self.shape = name, tuple(int(s) for s in shape)


def _broadcast(*shapes):
    return tuple(np.broadcast_shapes(*shapes))


def _ints(v):
    return "[" + ",".join(str(int(i)) for i in v) + "]"


def _fp16(v):
    return f"fp16({float(np.float16(v))!r})"


def _fp16_finite(a):
    """True when every value is finite and stays finite once rounded to FP16 (|x| < 65520)."""
    with np.errstate(over="ignore"):
        return bool(np.isfinite(np.asarray(a, np.float32).astype(np.float16)).all())


class Weights:
    """The constants of a program's functions; equal arrays share one MILBlob record."""

    def __init__(self):
        self.blobs, self._index = [], {}

    def add(self, a):
        key = hashlib.sha256(a.tobytes()).digest()
        if key not in self._index:
            self._index[key] = len(self.blobs)
            self.blobs.append(a)
        return self._index[key]

    def bin(self):
        return milblob(self.blobs)


class Graph:
    def __init__(self, name="main", weights=None):
        self.name, self.weights = name, weights or Weights()
        self.inputs, self.nodes, self.outputs, self.blobs = [], [], [], self.weights.blobs
        self._names = set()

    def _name(self, stem):
        name, i = stem, 0
        while name in self._names:
            i += 1
            name = f"{stem}_{i}"
        self._names.add(name)
        return name

    def input(self, name, shape):
        v = Var(self._name(name), shape)
        self.inputs.append(v)
        return v

    def const(self, array, name="w"):
        a = np.ascontiguousarray(array, np.float32)
        v = Var(self._name(name), a.shape)
        if not _fp16_finite(a):
            raise ValueError(f"{self.name}: constant {v.name} is non-finite or overflows float16")
        self.nodes.append(("const", v, {"index": self.weights.add(a)}))
        return v

    def output(self, v):
        self.outputs.append(v)
        return v

    def op(self, kind, out_shape, name=None, **args):
        v = Var(self._name(name or kind), out_shape)
        self.nodes.append((kind, v, args))
        return v

    def _binary(self, kind, x, y, name):
        if not isinstance(y, Var):
            if not _fp16_finite(y):
                raise ValueError(f"{self.name}: {kind} scalar {y!r} is non-finite or overflows float16")
            return self.op(kind, x.shape, name, x=x, y=float(y))
        return self.op(kind, _broadcast(x.shape, y.shape), name, x=x, y=y)

    def add(self, x, y, name=None):
        return self._binary("add", x, y, name)

    def sub(self, x, y, name=None):
        return self._binary("sub", x, y, name)

    def mul(self, x, y, name=None):
        return self._binary("mul", x, y, name)

    def unary(self, kind, x, name=None):
        if kind in ("inverse", "log", "rsqrt"):
            return self.op(kind, x.shape, name, x=x, epsilon=0.0)
        return self.op(kind, x.shape, name, x=x)

    def reduce(self, kind, x, axes, name=None):
        shape = [1 if i in axes else s for i, s in enumerate(x.shape)]
        return self.op("reduce_" + kind, shape, name, x=x, axes=tuple(axes))

    def softmax(self, x, axis, name=None):
        return self.op("softmax", x.shape, name, x=x, axis=axis)

    def slice(self, x, axis, begin, end, stride=1, name=None):
        if len(x.shape) != 4 or not (0 <= axis < 4 and 0 <= begin < end <= x.shape[axis] and stride >= 1):
            raise ValueError(f"{self.name}: slice [{begin}:{end}:{stride}] on axis {axis} is outside shape {x.shape}")
        b, e, s = [0] * 4, list(x.shape), [1] * 4
        b[axis], e[axis], s[axis] = begin, end, stride
        shape = list(x.shape)
        shape[axis] = len(range(begin, end, stride))
        return self.op("slice_by_index", shape, name, x=x, begin=b, end=e, stride=s)

    def reshape(self, x, shape, name=None):
        if any(d < 1 for d in shape) or np.prod(shape) != np.prod(x.shape):
            raise ValueError(f"{self.name}: cannot reshape {x.shape} to {tuple(shape)}")
        return self.op("reshape", shape, name, x=x, shape=tuple(shape))

    def concat(self, values, axis, name=None):
        shape = list(values[0].shape)
        rest = shape[:axis] + shape[axis + 1:]
        if not 0 <= axis < len(shape) or any(list(v.shape[:axis] + v.shape[axis + 1:]) != rest for v in values):
            raise ValueError(f"{self.name}: cannot concat {[v.shape for v in values]} on axis {axis}")
        shape[axis] = sum(v.shape[axis] for v in values)
        return self.op("concat", shape, name, values=tuple(values), axis=axis)

    def matmul(self, x, y, transpose_x=False, name=None):
        m, inner = (x.shape[-1], x.shape[-2]) if transpose_x else (x.shape[-2], x.shape[-1])
        if inner != y.shape[-2]:
            raise ValueError(f"{self.name}: matmul of {x.shape} (transpose_x={transpose_x}) and {y.shape}")
        shape = _broadcast(x.shape[:-2], y.shape[:-2]) + (m, y.shape[-1])
        return self.op("matmul", shape, name, x=x, y=y, transpose_x=transpose_x, transpose_y=False)

    def conv(self, x, weight, bias=None, stride=(1, 1), pad=(0, 0, 0, 0), groups=1, name=None):
        w = self.const(weight, (name or "conv") + "_w")
        b = None if bias is None else self.const(bias, (name or "conv") + "_b")
        o, ig, kh, kw = w.shape
        h = (x.shape[2] + pad[0] + pad[1] - kh) // stride[0] + 1
        wd = (x.shape[3] + pad[2] + pad[3] - kw) // stride[1] + 1
        if x.shape[:2] != (1, ig * groups) or o % groups or min(h, wd) < 1 or (b and b.shape != (o,)):
            raise ValueError(f"{self.name}: conv of {x.shape} with weight {w.shape}, groups {groups}, "
                             f"bias {b and b.shape}, stride {stride}, pad {pad}")
        return self.op("conv", (1, o, h, wd), name, x=x, weight=w, bias=b, strides=tuple(stride),
                       pad=tuple(pad), groups=groups)

    def function(self):
        def t(v):
            return f"tensor<fp16, {_ints(v.shape)}>"

        lines, offsets = [], blob_offsets(self.blobs)
        sig = ", ".join(f"{t(v)} {v.name}" for v in self.inputs)
        lines.append(f"    func {self.name}<ios18>({sig}) {{")
        for kind, v, a in self.nodes:
            nm = f'[name=string("{v.name}")]'
            if kind == "const":
                lines.append(f"        {t(v)} {v.name} = const()" + nm[:-1] + f", val={t(v)}(BLOBFILE("
                             f'path=string("@model_path/weights/weight.bin"), offset=uint64({offsets[a["index"]]})))];')
                continue
            args = []
            for k, x in a.items():
                if x is None:
                    continue
                if isinstance(x, Var):
                    args.append(f"{k}={x.name}")
                elif k == "values":
                    args.append(f"values=({', '.join(y.name for y in x)})")
                elif isinstance(x, bool):
                    args.append(f"{k}=bool({'true' if x else 'false'})")
                elif isinstance(x, float):
                    args.append(f"{k}={_fp16(x)}")
                elif isinstance(x, int):
                    args.append(f"{k}=int32({x})")
                else:
                    args.append(f"{k}=tensor<int32, [{len(x)}]>({_ints(x)})")
            if kind == "conv":
                args.append('pad_type=string("custom")')
                args.append("dilations=tensor<int32, [2]>([1,1])")
            if kind.startswith("reduce_"):
                args.append("keep_dims=bool(true)")
            if kind == "concat":
                args.append("interleave=bool(false)")
            lines.append(f"        {t(v)} {v.name} = {kind}({', '.join(args)}){nm};")
        lines.append("    } -> (" + ", ".join(v.name for v in self.outputs) + ");")
        return "\n".join(lines)

    def run(self, feeds, fp16=False):
        q = (lambda a: a.astype(np.float16).astype(np.float32)) if fp16 else (lambda a: a.astype(np.float32))
        uses = {}
        for _, _, a in self.nodes:
            for x in a.values():
                for y in (x if isinstance(x, tuple) else (x,)):
                    if isinstance(y, Var):
                        uses[y.name] = uses.get(y.name, 0) + 1
        keep = {v.name for v in self.outputs}
        env = {v.name: q(np.asarray(feeds[v.name], np.float32).reshape(v.shape)) for v in self.inputs}
        with np.errstate(all="ignore"):
            for kind, v, a in self.nodes:
                def val(k, a=a):
                    return env[a[k].name]

                if kind == "const":
                    # Equal bytes share one blob whatever their shape; the shape is the variable's.
                    r = self.blobs[a["index"]].reshape(v.shape)
                elif kind in _BIN:
                    y = a["y"]
                    r = _BIN[kind](val("x"), env[y.name] if isinstance(y, Var) else q(np.float32(y)))
                else:
                    r = _OPS[kind](val, a, env)
                assert r.shape == v.shape, (kind, v.name, r.shape, v.shape)
                env[v.name] = q(r)
                for x in a.values():
                    for y in (x if isinstance(x, tuple) else (x,)):
                        if isinstance(y, Var):
                            uses[y.name] -= 1
                            if not uses[y.name] and y.name not in keep:
                                del env[y.name]
        return {v.name: env[v.name] for v in self.outputs}


def mil(graphs):
    """One program of functions that were built on the same Weights."""
    assert all(g.weights is graphs[0].weights for g in graphs)
    return "program(1.3)\n{\n" + "\n".join(g.function() for g in graphs) + "\n}\n"


def blob_offsets(blobs):
    offsets, end = [], 64
    for a in blobs:
        m = (end + 63) & ~63
        offsets.append(m)
        end = m + 64 + a.size * 2
    return offsets


def milblob(blobs):
    out = bytearray(struct.pack("<II", len(blobs), 2).ljust(64, b"\0"))
    for a, m in zip(blobs, blob_offsets(blobs), strict=True):
        out += b"\0" * (m - len(out))
        data = a.astype(np.float16).tobytes()
        out += struct.pack("<IIQQ", 0xDEADBEEF, 1, len(data), m + 64).ljust(64, b"\0") + data
    return bytes(out)


_BIN = {"add": np.add, "sub": np.subtract, "mul": np.multiply}


def _conv(val, a, env):
    x, w = val("x"), val("weight")
    g, (sh, sw), (pt, pb, pl, pr) = a["groups"], a["strides"], a["pad"]
    x = np.pad(x[0], ((0, 0), (pt, pb), (pl, pr)))
    o, ig, kh, kw = w.shape
    h, wd = (x.shape[1] - kh) // sh + 1, (x.shape[2] - kw) // sw + 1
    xg = x.reshape(g, ig, *x.shape[1:])
    wg = w.reshape(g, o // g, ig, kh, kw)
    out = np.zeros((g, o // g, h, wd), np.float32)
    for i in range(kh):
        for j in range(kw):
            patch = xg[:, :, i:i + sh * (h - 1) + 1:sh, j:j + sw * (wd - 1) + 1:sw]
            if ig == 1 and o == g:
                out += wg[:, :, 0, i, j][:, :, None, None] * patch
            else:
                out += np.einsum("goi,gihw->gohw", wg[:, :, :, i, j], patch, optimize=True)
    out = out.reshape(1, o, h, wd)
    if a.get("bias") is not None:
        out += val("bias").reshape(1, o, 1, 1)
    return out


def _softmax(x, axis):
    e = np.exp(x - x.max(axis, keepdims=True))
    return e / e.sum(axis, keepdims=True)


def _matmul(val, a, env):
    x, y = val("x"), val("y")
    return np.matmul(np.swapaxes(x, -1, -2) if a["transpose_x"] else x, y)


_OPS = {
    "exp": lambda val, a, env: np.exp(val("x")),
    "abs": lambda val, a, env: np.abs(val("x")),
    "inverse": lambda val, a, env: 1 / val("x"),
    "log": lambda val, a, env: np.log(val("x")),
    "rsqrt": lambda val, a, env: 1 / np.sqrt(val("x")),
    "softmax": lambda val, a, env: _softmax(val("x"), a["axis"]),
    "reduce_mean": lambda val, a, env: val("x").mean(a["axes"], keepdims=True),
    "reduce_sum": lambda val, a, env: val("x").sum(a["axes"], keepdims=True),
    "reduce_max": lambda val, a, env: val("x").max(a["axes"], keepdims=True),
    "slice_by_index": lambda val, a, env: val("x")[tuple(slice(b, e, s) for b, e, s in
                                                          zip(a["begin"], a["end"], a["stride"], strict=True))],
    "reshape": lambda val, a, env: val("x").reshape(a["shape"]),
    "concat": lambda val, a, env: np.concatenate([env[v.name] for v in a["values"]], a["axis"]),
    "matmul": _matmul,
    "conv": _conv,
}
