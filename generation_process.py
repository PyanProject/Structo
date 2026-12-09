"""Contain each Windows GPU attempt in a kill-on-close Job Object."""
import ctypes
from ctypes import wintypes
from contextlib import contextmanager, ExitStack
import errno
import os
from subprocess import list2cmdline
from tempfile import TemporaryFile
from time import monotonic, sleep

from generation_artifacts import INVALID_OBJ_EXIT, OBJ_TOO_LARGE_EXIT, InvalidOBJ, OBJTooLarge


GPU_JOB_NAME = r"Global\StructoGenerationGPU0"
JOB_MEMORY_BYTES = 12 * 1024 ** 3


class GPUSlotBusy(Exception):
    pass


@contextmanager
def windows_gpu_lock(path):
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    open_file = kernel.CreateFileW
    open_file.argtypes = [
        wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
        wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE,
    ]
    open_file.restype = wintypes.HANDLE
    close_handle = kernel.CloseHandle
    close_handle.argtypes = [wintypes.HANDLE]
    close_handle.restype = wintypes.BOOL

    generic_write = 0x40000000
    share_read = 0x00000001
    open_always = 4
    normal_attributes = 0x80
    # Every contender requests write access while allowing only readers.
    handle = open_file(str(path), generic_write, share_read, None, open_always, normal_attributes, None)
    if handle == ctypes.c_void_p(-1).value:
        error = ctypes.get_last_error()
        if error == 32:  # ERROR_SHARING_VIOLATION
            raise GPUSlotBusy
        raise ctypes.WinError(error)
    try:
        yield
    finally:
        if not close_handle(handle):
            raise ctypes.WinError(ctypes.get_last_error())


@contextmanager
def gpu_slot(project):
    root = project / "output" / "worker"
    if root.resolve() != root:
        raise SystemExit("The worker staging directory must be a local directory outside static.")
    root.mkdir(parents=True, exist_ok=True)
    lock = root / "gpu.lock"
    if lock.resolve() != lock:
        raise SystemExit("The GPU lock must be a local file in the worker directory.")
    if os.name == "nt":
        with windows_gpu_lock(lock):
            yield root
        return

    import fcntl

    with lock.open("a+b") as file:
        try:
            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            if error.errno in {errno.EACCES, errno.EAGAIN, errno.EDEADLK}:
                raise GPUSlotBusy from error
            raise
        try:
            yield root
        finally:
            fcntl.flock(file, fcntl.LOCK_UN)


class BasicLimits(ctypes.Structure):
    _fields_ = [
        ("process_time", ctypes.c_longlong), ("job_time", ctypes.c_longlong),
        ("flags", wintypes.DWORD), ("min_working_set", ctypes.c_size_t),
        ("max_working_set", ctypes.c_size_t), ("active_limit", wintypes.DWORD),
        ("affinity", ctypes.c_size_t), ("priority", wintypes.DWORD),
        ("scheduling", wintypes.DWORD),
    ]


class ExtendedLimits(ctypes.Structure):
    _fields_ = [
        ("basic", BasicLimits), ("io", ctypes.c_ulonglong * 6),
        ("memory", ctypes.c_size_t * 4),
    ]


class Accounting(ctypes.Structure):
    _fields_ = [
        ("times", ctypes.c_longlong * 4), ("faults", wintypes.DWORD),
        ("total", wintypes.DWORD), ("active", wintypes.DWORD),
        ("terminated", wintypes.DWORD),
    ]


class WindowsJob:
    def __init__(self, name, *, wait_seconds=0):
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        handle, pointer, dword = wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD
        signatures = {
            "CreateJobObjectW": (handle, [pointer, wintypes.LPCWSTR]),
            "SetInformationJobObject": (wintypes.BOOL, [handle, ctypes.c_int, pointer, dword]),
            "AssignProcessToJobObject": (wintypes.BOOL, [handle, handle]),
            "OpenProcess": (handle, [dword, wintypes.BOOL, dword]),
            "ResumeThread": (dword, [handle]),
            "WaitForSingleObject": (dword, [handle, dword]),
            "TerminateJobObject": (wintypes.BOOL, [handle, wintypes.UINT]),
            "QueryInformationJobObject": (
                wintypes.BOOL, [handle, ctypes.c_int, pointer, dword, pointer],
            ),
            "CloseHandle": (wintypes.BOOL, [handle]),
        }
        for symbol, (result, arguments) in signatures.items():
            function = getattr(kernel, symbol)
            function.restype, function.argtypes = result, arguments
        self.kernel = kernel
        self.name = name
        self.wait_seconds = wait_seconds

    def __enter__(self):
        deadline = monotonic() + self.wait_seconds
        while True:
            ctypes.set_last_error(0)
            self.handle = self.kernel.CreateJobObjectW(None, self.name)
            error = ctypes.get_last_error()
            if not self.handle:
                raise SystemExit("Cannot reserve Windows GPU process containment.")
            if error != 183:  # ERROR_ALREADY_EXISTS
                break
            # Do not keep the previous job alive while its processes exit.
            self.__exit__()
            remaining = deadline - monotonic()
            if remaining <= 0:
                raise SystemExit("A previous GPU process tree still owns containment.")
            sleep(min(0.1, remaining))
        limits = ExtendedLimits()
        # KILL_ON_JOB_CLOSE | JOB_MEMORY. This caps host commit, not CUDA VRAM.
        limits.basic.flags = 0x2000 | 0x0200
        limits.memory[1] = JOB_MEMORY_BYTES
        if not self.kernel.SetInformationJobObject(self.handle, 9, ctypes.byref(limits), ctypes.sizeof(limits)):
            self.__exit__()
            raise SystemExit("Cannot configure Windows GPU process containment.")
        return self

    def __exit__(self, *_):
        self.kernel.CloseHandle(self.handle)

    def assign(self, process_handle):
        if not self.kernel.AssignProcessToJobObject(self.handle, process_handle):
            raise ctypes.WinError(ctypes.get_last_error())

    def resume(self, thread_handle):
        if self.kernel.ResumeThread(thread_handle) == 0xFFFFFFFF:
            raise ctypes.WinError(ctypes.get_last_error())

    def stop(self, root):
        deadline = monotonic() + 10
        # Keep handles to the current members. Job accounting can reach zero just
        # before Windows signals their process handles.
        with ExitStack() as handles:
            members = [root]
            for pid in self.process_ids():
                handle = self.kernel.OpenProcess(0x100000, False, pid)  # SYNCHRONIZE
                if handle:
                    handles.callback(self.kernel.CloseHandle, handle)
                    members.append(handle)
                elif ctypes.get_last_error() != 87:  # Process already exited.
                    raise SystemExit("Cannot verify GPU process tree membership. Worker stopped.")
            if not self.kernel.TerminateJobObject(self.handle, 1):
                raise SystemExit("Cannot terminate the GPU process tree. Worker stopped.")
            for member in members:
                remaining_ms = max(0, int((deadline - monotonic()) * 1000))
                if self.kernel.WaitForSingleObject(member, remaining_ms) != 0:
                    raise SystemExit("GPU process exit could not be confirmed. Worker stopped.")
        info = Accounting()
        while monotonic() < deadline:
            if not self.kernel.QueryInformationJobObject(self.handle, 1, ctypes.byref(info), ctypes.sizeof(info), None):
                break
            if info.active == 0:
                return
            sleep(0.05)
        raise SystemExit("GPU process tree exit could not be confirmed. Worker stopped.")

    def process_ids(self):
        for capacity in (16, 256, 4096):
            class ProcessList(ctypes.Structure):
                _fields_ = [
                    ("assigned", wintypes.DWORD), ("listed", wintypes.DWORD),
                    ("pids", ctypes.c_size_t * capacity),
                ]

            info = ProcessList()
            if self.kernel.QueryInformationJobObject(self.handle, 3, ctypes.byref(info), ctypes.sizeof(info), None):
                return info.pids[:info.listed]
            if ctypes.get_last_error() != 234:  # ERROR_MORE_DATA
                break
        raise SystemExit("Cannot enumerate the GPU process tree. Worker stopped.")


def run_contained(command, payload, lost, deadline, *, job_name=GPU_JOB_NAME):
    import _winapi
    import msvcrt
    from subprocess import STARTUPINFO

    if lost.is_set() or monotonic() >= deadline:
        raise TimeoutError("Generation attempt ended before launch.")
    env = {key: value for key, value in os.environ.items()
           if key.upper() not in {"STRUCTO_WORKER_TOKEN", "STRUCTO_DATABASE_URL", "STRUCTO_TEST_DATABASE_URL"}}
    with WindowsJob(job_name) as job:
        with TemporaryFile() as stdin, open(os.devnull, "wb") as silent:
            stdin.write(payload)
            stdin.seek(0)
            child_input = msvcrt.get_osfhandle(stdin.fileno())
            child_output = msvcrt.get_osfhandle(silent.fileno())
            handles = [child_input, child_output]
            for handle in handles:
                os.set_handle_inheritable(handle, True)
            startup = STARTUPINFO(
                dwFlags=_winapi.STARTF_USESTDHANDLES, hStdInput=child_input,
                hStdOutput=child_output, hStdError=child_output,
                lpAttributeList={"handle_list": handles},
            )
            # Assign the suspended interpreter before even the venv launcher can spawn.
            create_suspended = 0x00000004
            child, thread, _, _ = _winapi.CreateProcess(
                command[0], list2cmdline(command), None, None, True,
                create_suspended, env, None, startup,
            )
            try:
                try:
                    job.assign(child)
                except BaseException:
                    _winapi.TerminateProcess(child, 1)
                    if _winapi.WaitForSingleObject(child, 10000) != _winapi.WAIT_OBJECT_0:
                        raise SystemExit("Suspended child exit could not be confirmed. Worker stopped.")
                    raise
                try:
                    if lost.is_set() or monotonic() >= deadline:
                        raise TimeoutError("Generation attempt ended before launch.")
                    job.resume(thread)
                    while not lost.is_set() and monotonic() < deadline:
                        if _winapi.WaitForSingleObject(child, 0) == _winapi.WAIT_OBJECT_0:
                            status = _winapi.GetExitCodeProcess(child)
                            if status == OBJ_TOO_LARGE_EXIT:
                                raise OBJTooLarge("OBJ size exceeds 64 MiB.")
                            if status == INVALID_OBJ_EXIT:
                                raise InvalidOBJ("Shap-E did not produce a valid OBJ.")
                            if status:
                                raise RuntimeError("Generation child failed.")
                            return
                        lost.wait(0.1)
                    raise TimeoutError("Generation attempt ended.")
                finally:
                    job.stop(child)
            finally:
                _winapi.CloseHandle(thread)
                _winapi.CloseHandle(child)
