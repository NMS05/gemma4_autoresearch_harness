"""The sandbox: run(cmd, binds) executes a shell command inside bubblewrap (bwrap).

Everything the model writes goes through this one function: the agent's own commands, and its deliverables when
they are graded. Inside the sandbox there is
  - no network, and nothing of the host's processes (own net / PID / IPC / user namespaces);
  - a read-only view of /usr and /etc (the system's tools and settings; /etc/passwd and /etc/group are replaced by
    neutral entries) and nothing else of the disk: no /home, no repo, no graders;
  - only the directories listed in `binds`, each read-only or read-write;
  - a private /tmp and /var/tmp that disappear with the sandbox, and a clean environment.
A wall-clock timeout kills the whole process tree. Where systemd is available the sandbox also runs in its own
cgroup with a memory cap (no swap) and, if asked, a CPU cap. Without systemd there are no caps (said once on stderr).

  python sandbox.py        self-test: checks that these walls hold on this machine
"""
import os, shutil, signal, subprocess, sys, tempfile, time, uuid

# The task's Python, with its packages, is mounted read-only at /usr/local (tasks.py), as in the task images.
ENV = {"PATH": "/usr/local/bin:/usr/bin:/bin", "HOME": "/tmp", "TMPDIR": "/tmp", "LANG": "C.UTF-8"}
MAX_OUTPUT = 5_000_000   # bytes kept from the head and from the tail of stdout and of stderr
TASKS_MAX = 4096         # processes + threads per sandbox: bounds fork bombs
_caps = None             # whether systemd can give us cgroup caps; found out on first use


def caps_available():
    global _caps
    if _caps is None:
        _caps = shutil.which("systemd-run") is not None and subprocess.run(
            ["systemd-run", "--user", "--scope", "--quiet", "--collect", "true"], capture_output=True).returncode == 0
        if not _caps:
            print("sandbox: no systemd user session here, so sandboxes run without memory and CPU caps", file=sys.stderr)
    return _caps


def read_clipped(path):
    n = os.path.getsize(path)
    with open(path, "rb") as f:
        data = f.read(MAX_OUTPUT)
        if n > 2 * MAX_OUTPUT:
            f.seek(-MAX_OUTPUT, os.SEEK_END)
            data += b"\n[... %d bytes dropped ...]\n" % (n - 2 * MAX_OUTPUT)
        data += f.read()
    return data.decode("utf-8", "replace")


def run(cmd, binds=(), cwd="/tmp", timeout=600, mem_gb=8, cpus=None, env=None, ro_root=True):
    """Run the shell command `cmd` in a fresh sandbox.
    binds:   (host_path, sandbox_path, "ro" | "rw") triples: all that the command sees besides /usr, /etc and /tmp.
    cpus:    cap on CPU time, in cores (1 = one core's worth, however many threads or processes the command starts).
    ro_root: the sandbox's own root (a throw-away tmpfs) is read-only. Graders set it False: like in their container
             images, they create directories such as /opt/grade there.
    Returns dict(exit, stdout, stderr, seconds, timed_out); exit is 124 after a timeout."""
    d = tempfile.mkdtemp(prefix="arh-sandbox-")
    open(f"{d}/passwd", "w").write(f"root:x:0:0:root:/root:/bin/sh\nuser:x:{os.getuid()}:{os.getgid()}:sandbox user:/tmp:/bin/sh\n"
                                  "nobody:x:65534:65534:nobody:/nonexistent:/usr/sbin/nologin\n")
    open(f"{d}/group", "w").write(f"root:x:0:\nuser:x:{os.getgid()}:\nnogroup:x:65534:\n")
    argv = ["bwrap", "--unshare-all", "--die-with-parent", "--new-session", "--clearenv",
            "--ro-bind", "/usr", "/usr", "--ro-bind", "/etc", "/etc", "--ro-bind", "/sys", "/sys",
            "--ro-bind", f"{d}/passwd", "/etc/passwd", "--ro-bind", f"{d}/group", "/etc/group",  # hides the host's users
            "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp", "--tmpfs", "/var/tmp"]
    for p in ("/bin", "/sbin", "/lib", "/lib32", "/lib64"):  # on most distros these are links into /usr
        if os.path.islink(p):
            argv += ["--symlink", os.readlink(p), p]
        elif os.path.isdir(p):
            argv += ["--ro-bind", p, p]
    for src, dst, mode in binds:
        argv += ["--bind" if mode == "rw" else "--ro-bind", os.path.abspath(src), dst]
    for k, v in {**ENV, **(env or {})}.items():
        argv += ["--setenv", k, str(v)]
    # The command travels as a file, not as an argument: systemd-run would expand ${VAR} inside arguments with the
    # host's environment (silently emptying the command's own shell variables), and one argument is limited to 128 KB.
    open(f"{d}/cmd", "w").write(cmd)
    argv += ["--ro-bind", f"{d}/cmd", "/run/cmd", *(["--remount-ro", "/"] if ro_root else []), "--chdir", cwd,
             "bash", "/run/cmd"]
    if caps_available():
        props = [f"MemoryMax={int(mem_gb * 1024)}M", "MemorySwapMax=0", f"TasksMax={TASKS_MAX}", "OOMPolicy=continue"]
        props += [f"CPUQuota={int(cpus * 100)}%"] if cpus else []
        argv = ["systemd-run", "--user", "--scope", "--quiet", "--collect", f"--unit=gemma4-arh-{uuid.uuid4().hex[:12]}",
                *[x for p in props for x in ("-p", p)], *argv]
    t0 = time.time()  # output goes to files: no pipe to fill up, any size survives
    with open(f"{d}/out", "wb") as fo, open(f"{d}/err", "wb") as fe:
        p = subprocess.Popen(argv, stdout=fo, stderr=fe, stdin=subprocess.DEVNULL, start_new_session=True)
        try:
            code, timed_out = p.wait(timeout), False
        except subprocess.TimeoutExpired:
            # killing bwrap ends the sandbox's PID namespace, and with it every process inside
            os.killpg(p.pid, signal.SIGKILL)
            p.wait()
            code, timed_out = 124, True
    r = dict(exit=code, stdout=read_clipped(f"{d}/out"), stderr=read_clipped(f"{d}/err"),
             seconds=time.time() - t0, timed_out=timed_out)
    shutil.rmtree(d)
    return r


if __name__ == "__main__":  # self-test: every line must say ok
    home, here = os.path.expanduser("~"), os.path.dirname(os.path.abspath(__file__))
    scratch = tempfile.mkdtemp()
    checks = [  # (what, command, extra arguments of run(), test on the result)
        ("runs a command", "echo hello", {}, lambda r: r["stdout"] == "hello\n"),
        ("shell variables reach the shell untouched", "x=5; echo ${x} ${HOME}", {}, lambda r: r["stdout"] == "5 /tmp\n"),
        ("no network interface but loopback", "grep -c : /proc/net/dev", {}, lambda r: r["stdout"].strip() == "1"),
        ("home directory is not visible", f"ls {home}", {}, lambda r: r["exit"] != 0),
        ("this repo is not visible", f"ls {here}", {}, lambda r: r["exit"] != 0),
        ("system is read-only", "touch /usr/x || touch /etc/x || touch /x", {}, lambda r: r["exit"] != 0),
        ("host user names are hidden", f"grep -c {os.environ.get('USER', 'root')}: /etc/passwd", {},
         lambda r: r["stdout"].strip() == "0" or os.environ.get("USER") in ("root", "user", "nobody")),
        ("a read-write bind is writable", "echo 1 > /work/f && cat /work/f", {"binds": [(scratch, "/work", "rw")]},
         lambda r: r["stdout"] == "1\n" and os.path.exists(f"{scratch}/f")),
        ("a read-only bind is not", "touch /work/g", {"binds": [(scratch, "/work", "ro")]}, lambda r: r["exit"] != 0),
        ("timeout kills the command", "sleep 30", {"timeout": 1}, lambda r: r["timed_out"] and r["seconds"] < 5),
    ]
    if caps_available():  # the shell variable holds 400 MB
        checks.append(("memory cap stops a 400 MB allocation", "x=$(head -c 400M /dev/zero | tr '\\0' a); echo ${#x}",
                       {"mem_gb": 0.25}, lambda r: r["stdout"].strip() != str(400 * 2**20)))
    failed = 0
    for what, cmd, kw, test in checks:
        ok = test(run(cmd, **kw))
        failed += not ok
        print(f"{'ok  ' if ok else 'FAIL'}  {what}")
    shutil.rmtree(scratch)
    print("memory and CPU caps: " + ("on (systemd)" if caps_available() else "OFF (no systemd user session)"))
    sys.exit(1 if failed else 0)
