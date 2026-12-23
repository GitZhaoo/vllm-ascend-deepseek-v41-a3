"""CPU mock unit test for issue #21566 chunked aclrtHostRegisterV2.

Usage: python3 test_engram_chunked_register_21566.py <patched_npu.py>

Extracts the helper and both UVA buffer classes from the patched engene module
via AST and runs them against fake CANN/ctypes/torch shims, so it needs no NPU
hardware.  Verifies:
  * chunk boundaries (<= 5 GiB, aligned to CHUNK_ROWS, complete coverage)
  * ptcs alignment with CHUNK_ROWS when per-chunk device bases are not linear
  * chunked close() cleanup, retry-safe ordering, rollback on partial failure
  * SharedUvaBuffer collective path and chunked unregister
"""

import ast
import sys


class RuntimeError(Exception):
    pass


class OSError(OSError):
    pass


def make_ctypes():
    class CV:
        def __init__(self, value=0):
            self.value = value

    class FakeBuf:
        def __init__(self, n=0):
            self.n = n

    class BufFactory:
        @staticmethod
        def from_address(addr):
            return FakeBuf(0)

    class CCharTok:
        def __mul__(self, n):
            return BufFactory()

        @staticmethod
        def from_buffer(buf):
            return buf

    class CDLLCls:
        pass

    class CT:
        c_void_p = CV
        c_char = CCharTok()
        c_size_t = int
        c_uint64 = int
        c_uint32 = int
        c_int = int
        CDLL = CDLLCls

        @staticmethod
        def byref(obj):
            return obj

        @staticmethod
        def addressof(obj):
            return 0x7000_0000

        @staticmethod
        def POINTER(t):
            return t

    return CT()


def make_torch(log):
    class DType:
        def __init__(self, size):
            self.size = size

        def element_size(self):
            return self.size

    class Dev:
        def __init__(self, type_name):
            self.type = type_name

    class FT:
        def __init__(self, vals=None, dtype=None, device="cpu", count=None):
            self.vals = list(vals) if isinstance(vals, (list, tuple)) else vals
            self.dtype = dtype
            self.device = Dev(device if isinstance(device, str) else "cpu")
            self.shape = ()
            self.count = count

        def __getattr__(self, name):
            if name.startswith("dev"):
                return self.device
            raise AttributeError(name)

        def numel(self):
            n = 1
            for d in self.shape:
                n *= d
            return n

        def element_size(self):
            return self.dtype.size

        def reshape(self, shape):
            self.shape = tuple(shape)
            return self

        def zero_(self):
            return self

        @property
        def devide(self):
            return self.device

    class SizeCls:
        def __init__(self, shape):
            self.shape = tuple(shape)

        def numel(self):
            n = 1
            for d in self.shape:
                n *= d
            return n

    class Npu:
        def __init__(self):
            self.sync = 0

        def synchronize(self):
            self.sync += 1
            log.append("sync")

    class Torch:
        int8 = DType(1)
        uint8 = DType(1)
        bfloat16 = DType(2)
        float32 = DType(4)
        float64 = DType(8)
        int64 = DType(8)
        Tensor = FT
        dtype = DType
        Size = SizeCls

        def __init__(self):
            self.npu = Npu()
            self.sync = 0

        def __getattr__(self, name):
            if name in ("npu", "Size", "Tensor", "int8", "uint8", "bfloat16", "float32", "int64", "dtype"):
                return getattr(self, name)
            return type(name, (), {})

        @staticmethod
        def empty(shape, dtype=None, device=None):
            return DType(dtype.size if dtype is not None else 1)

        @staticmethod
        def frombuffer(buf, dtype=None, count=None):
            return FT([], dtype=dtype, count=count)

        @staticmethod
        def tensor(vals, dtype=None, device="cpu"):
            return FT(list(vals), dtype=dtype, device=device)

    return Torch()


class Namespace:
    def __init__(self, **kw):
        for k, v in kw.items():
            setattr(self, k, v)


def make_lib(log, fail_on=None):
    state = {"reg": [], "unreg": [], "getdev": [], "free": 0, "alloc": 0, "dev_of": {}}

    def alloc(out, size, flags):
        state["alloc"] += 1
        out.value = 0x1000_0000
        return 0

    def register(ptr, size, flags):
        index = len(state["reg"])
        state["reg"].append((ptr.value, size))
        if fail_on is not None and index == fail_on:
            return 207001
        return 0

    def get_device_pointer(ptr, out, flags):
        # Deliberately non-linear per-chunk bases so linear blending fails.
        i = len(state["getdev"])
        state["getdev"].append(ptr.value)
        base = 0x4000_0000 + i * 0x1000_0000
        state["dev_of"][ptr.value] = base
        out.value = base
        return 0

    def unregister(ptr):
        state["unreg"].append(ptr.value)
        return 0

    def free_host(ptr):
        state["free"] += 1
        return 0

    lib = Namespace(
        aclrtMallocHost=alloc,
        aclrtFreeHost=free_host,
        aclrtHostRegisterV2=register,
        aclrtHostGetDevicePointer=get_device_pointer,
        aclrtHostUnregister=unregister,
    )
    return lib, state


def make_shared_memory():
    class SharedMemory:
        counter = 0

        def __init__(self, create=False, size=0, name=None):
            SharedMemory.counter += 1
            self.size = size
            self.name = name if name is not None else f"shm-{SharedMemory.counter}"
            self.buf = type("Buf", (), {"size": size})()
            self.unlinked = False
            self.closed = 0

        def unlink(self):
            self.unlinked = True

        def close(self):
            self.closed += 1

    return Namespace(SharedMemory=SharedMemory)


class Ctx:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def load_patched(path):
    src = open(path, "rb").read()
    tree = ast.parse(src)
    wanted = []
    for node in tree.body:
        name = getattr(node, "name", None)
        if isinstance(name, str):
            if name.startswith("HostUva") or name.startswith("SharedUva"):
                wanted.append(node)
            elif name.startswith("_host_registration") or name.startswith("_madv"):
                wanted.append(node)
        elif hasattr(node, "targets") and hasattr(node, "value"):
            names = []
            for t in node.targets:
                if hasattr(t, "id") and isinstance(t.id, str):
                    names.append(t.id)
            if any(n.startswith("CHUN") or n.startswith("MAX_HOST") for n in names):
                wanted.append(node)
    if len(wanted) < 4:
        raise AssertionError(f"expected patched nodes, got {len(wanted)}")
    log = []
    ns = {
        "RuntimeError": RuntimeError,
        "OSError": OSError,
        "AttributeError": AttributeError,
        "ValueError": ValueError,
        "FileNotFoundError": FileNotFoundError,
        "BaseException": BaseException,
        "Exception": Exception,
        "torch": make_torch(log), "cast": lambda x: x, "mmap": Namespace(mmap=lambda x: Namespace(madvise=lambda *a: None), MADV_HUGEPAGE=1, madvise=lambda *a: None),
        "ctypes": make_ctypes(),
        "logging": Namespace(INFO=20),
        "logger": Namespace(info=lambda *a, **k: None, warning=lambda *a, **k: None, isEnabledFor=lambda level: False),
        "DeviceOperator": Namespace(
            host_register_flags=lambda: 0,
        ),
        "shared_memory": Namespace(SharedMemory=make_shared_memory().SharedMemory),
        "patch": lambda *a, **k: Ctx(),
        "dist": Namespace(
            get_global_rank=lambda group, rank: rank,
            broadcast_object_list=lambda payload, *, src, group: None,
            all_gather_object=lambda errers, error, *, group: errers.__setitem__(0, error),
            barrier=lambda *, group: None,
        ),
        "log": log,
        "monotonic": lambda: 10.0,
    }
    code = ast.fix_missing_locations(ast.Module(body=wanted, type_ignores=[]))
    exec(compile(code, path, "exec"), ns)
    return ns, log


def make_owner():
    class Owner:
        def __init__(self):
            self.buffers = {}

        def register_buffer(self, name, tensor, persistent=False):
            self.buffers[name] = tensor

    return Owner()


def test_chunks(ns):
    chunks_fn = None
    for k, v in ns.items():
        if k.startswith("_host_registration"):
            chunks_fn = v
    assert chunks_fn is not None
    ck = ns["CHUNK_ROWS"]
    max_b = ns["MAX_HOST_REGISTER_BYTES"]
    assert ck == 1 << 22
    assert max_b == 5 << 30

    rows = 384_006_168
    rows_per_chunk = 5 * ck
    chunks = chunks_fn(rows, 256)
    assert len(chunks) == 19
    assert chunks[0] == (0, rows_per_chunk)
    assert chunks[-1] == (18 * rows_per_chunk, rows - 18 * rows_per_chunk)
    assert sum(c for _, c in chunks) == rows
    for start, count in chunks:
        assert start % ck == 0
        assert count * 256 <= max_b
        assert start + count <= rows
    assert chunks[-1][1] == 6_518_808
    one = chunks_fn(10, 256)
    assert one == [(0, 10)]
    assert chunks_fn(rows, 1024) [0][1] == ck
    try:
        chunks_fn(10, 2048)
    except (ValueError, RuntimeError):
        pass
    else:
        raise AssertionError("oversize row_bytes must be rejected")


def test_host(ns, log):
    HostCls = ns["HostUvaBuffer"]
    ck = ns["CHUNK_ROWS"]
    lib, state = None, None
    ns["_host_library"] = lambda: None
    import builtins
    # Replace the builtin lookup through the module namespace.
    libmaker = make_lib
    rows, width = 384_006_168, 256
    ns["_host_library"] = None

    class LibProxy:
        pass

    # Rebind acklib through the fake ctypes allocations.
    state = {"reg": [], "unreg": [], "getdev": [], "free": 0, "alloc": 0}
    def alloc(out, size, flags):
        state["alloc"] += 1
        out.value = 0x1000_0000
        return 0

    def register(ptr, size, flags):
        state["reg"].append((ptr.value, size))
        return 0

    def getdev(ptr, out, flags):
        i = len(state["getdev"])
        state["getdev"].append(ptr.value)
        out.value = 0x9000_0000 + i * 0x0100_0000
        return 0

    def unreg(ptr):
        state["unreg"].append(ptr.value)
        return 0

    def freeh(ptr):
        state["free"] += 1
        return 0

    lib = Namespace(
        aclrtMallocHost=alloc,
        aclrtHostRegisterV2=register,
        aclrtHostGetDevicePointer=getdev,
        aclrtHostUnregister=unreg,
        aclrtFreeHost=freeh,
    )
    ns["_host_library"] = lambda: lib
    owner = make_owner()
    buf = HostCls((rows, width), ns["torch"].int8, "cpu", "_codes_uva", owner)
    assert len(state["reg"]) == 19
    assert all(size <= (5 << 30) for _, size in state["reg"])
    assert sum(size for _, size in state["reg"]) == rows * width
    for i, (ptr, size) in enumerate(state["reg"]):
        assert ptr == 0x1000_0000 + i * (5 * ck) * width
    ptres = buf.ptrs.vals
    groups = (rows + ck - 1) // ck
    assert len(ptres) == groups == 92
    for g in range(groups):
        chunk_index = g // 5
        chunk_start = chunk_index * 5 * ck
        expected = 0x9000_0000 + chunk_index * 0x0100_0000 + (g * ck - chunk_start) * width
        assert ptres[g] == expected
    buf.close()
    assert state["unreg"] == [p for p, _ in state["reg"]]
    assert state["free"] == 1
    buf.close()
    assert len(state["unreg"]) == 19
    assert state["free"] == 1

    # Partial failure rollback (chunk 3 fails).
    state2 = {"reg": [], "unreg": [], "getdev": [], "free": 0, "alloc": 0}
    def register2(ptr, size, flags):
        i = len(state2["reg"])
        state2["reg"].append((ptr.value, size))
        return 207001 if i == 3 else 0

    lib2 = Namespace(
        aclrtMallocHost=alloc,
        aclrtHostRegisterV2=register2,
        aclrtHostGetDevicePointer=getdev,
        aclrtHostUnregister=lambda p: state2["unreg"].append(p.value) or 0,
        aclrtFreeHost=lambda p: state2.__setitem__("free", state2["free"] + 1) or 0,
    )
    ns["_host_library"] = lambda: lib2
    try:
        HostCls((rows, width), ns["torch"].int8, "cpu", "_codes_uva", make_owner())
    except RuntimeError as exc:
        assert "rc=207001" in str(exc)
    else:
        raise AssertionError("expected partial registration failure")
    assert len(state2["reg"]) == 4
    assert len(state2["unreg"]) == 3
    assert len(state2["getdev"]) == 0


def test_shared(ns, log):
    SharedCls = ns["SharedUvaBuffer"]
    rows, width = 40_000_000, 256
    state = {"reg": [], "unreg": [], "getdev": [], "free": 0}
    def alloc(out, size, flags):
        out.value = 0x1000_0000
        return 0

    def register(ptr, size, flags):
        state["reg"].append((ptr.value, size))
        return 0

    def getdev(ptr, out, flags):
        i = len(state["getdev"])
        state["getdev"].append(ptr.value)
        out.value = 0x5000_0000 + i * 0x0100_0000
        return 0

    def unreg(ptr):
        state["unreg"].append(ptr.value)
        return 0

    lib = Namespace(
        aclrtMallocHost=alloc,
        aclrtHostRegisterV2=register,
        aclrtHostGetDevicePointer=getdev,
        aclrtHostUnregister=unreg,
        aclrtFreeHost=lambda p: 0,
    )
    ns["_host_library"] = lambda: lib
    owner = make_owner()
    group = Namespace(cpu_group=None, rank_in_group=0, world_size=1)
    buf = SharedCls((rows, width), ns["torch"].int8, "cpu", group, "_codes_uva", owner)
    assert len(state["reg"]) == 2
    assert [p for p, _ in state["reg"]] == [0x7000_0000, 0x7000_0000 + 5 * ns["CHUNK_ROWS"] * width]
    ptres = buf.ptrs.vals
    groups = (rows + ns["CHUNK_ROWS"] - 1) // ns["CHUNK_ROWS"]
    assert len(ptres) == groups
    assert ptres[0] == 0x5000_0000
    assert ptres[5] == 0x5100_0000
    buf.close()
    assert state["unreg"] == [p for p, _ in state["reg"]]
    assert buf.shm is None

    # Partial shared registration failure: chunk 1 fails; chunk 0 rolled back.
    state2 = {"reg": [], "unreg": [], "getdev": []}
    def register2(ptr, size, flags):
        i = len(state2["reg"])
        state2["reg"].append((ptr.value, size))
        return 207001 if i == 1 else 0

    lib2 = Namespace(
        aclrtMallocHost=alloc,
        aclrtHostRegisterV2=register2,
        aclrtHostGetDevicePointer=getdev,
        aclrtHostUnregister=lambda p: state2["unreg"].append(p.value) or 0,
        aclrtFreeHost=lambda p: 0,
    )
    ns["_host_library"] = lambda: lib2
    try:
        SharedCls((rows, width), ns["torch"].int8, "cpu", group, "_codes_uva", make_owner())
    except RuntimeError as exc:
        assert "207001" in str(exc) or "initialization" in str(exc)
    else:
        raise AssertionError("expected shared partial failure")
    assert len(state2["reg"]) == 2
    assert len(state2["unreg"]) == 1


def main():
    path = sys.argv[1]
    ns, log = load_patched(path)
    test_chunks(ns)
    test_host(ns, log)
    test_shared(ns, log)
    print("OK_21566_CHUNKED_REGISTER_TESTS_PASSED")


main()
