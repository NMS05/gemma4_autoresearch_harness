"""Exec a command inside a Landlock domain: read access to the --ro paths, full access to the --rw
paths, nothing else; no TCP bind/connect; no signals or abstract unix sockets outside the domain.

Stands in for the ARE graders' privilege drop (runuser to uid 1001): inside our unprivileged bwrap
the grader cannot change uid, and Ubuntu's AppArmor policy forbids a nested bwrap, so the agent's
code is confined by Landlock instead. /tests (hidden data, grader) and /logs are never listed, so
they are unreadable. The domain is inherited by every descendant and cannot be lifted.
Usage: python3 landlock.py [--ro PATH]... [--rw PATH]... -- CMD [ARGS]..."""
import ctypes, os, struct, sys

RO_DEFAULT = ["/usr", "/etc", "/bin", "/sbin", "/lib", "/lib64", "/proc", "/sys", "/opt/arh"]
RW_DEFAULT = ["/dev", "/var/tmp"]  # /dev holds null, urandom and the private /dev/shm

SYS_CREATE, SYS_ADD_RULE, SYS_RESTRICT = 444, 445, 446
EXECUTE, WRITE_FILE, READ_FILE, READ_DIR = 1 << 0, 1 << 1, 1 << 2, 1 << 3
ALL_FS = (1 << 16) - 1                      # every fs right up to IOCTL_DEV (ABI 5)
FILE_ONLY = EXECUTE | WRITE_FILE | READ_FILE | (1 << 14) | (1 << 15)  # rights valid on a file
RO = EXECUTE | READ_FILE | READ_DIR
NET = 0b11                                  # BIND_TCP, CONNECT_TCP (ABI 4)
SCOPED = 0b11                               # ABSTRACT_UNIX_SOCKET, SIGNAL (ABI 6)

libc = ctypes.CDLL(None, use_errno=True)
libc.syscall.restype = ctypes.c_long


def check(ret, what):
    if ret < 0:
        raise OSError(ctypes.get_errno(), f"landlock {what}: {os.strerror(ctypes.get_errno())}")
    return ret


def main(argv):
    ro, rw = list(RO_DEFAULT) + [os.path.realpath(sys.base_prefix)], list(RW_DEFAULT)
    while argv[0] != "--":
        flag, path = argv[0], argv[1]
        (ro if flag == "--ro" else rw).append(path)
        argv = argv[2:]
    cmd = argv[1:]
    abi = check(libc.syscall(SYS_CREATE, None, 0, 1), "abi")
    assert abi >= 6, f"need Landlock ABI >= 6 (signal/socket scoping), have {abi}"
    attr = struct.pack("QQQ", ALL_FS, NET, SCOPED)
    fd = check(libc.syscall(SYS_CREATE, attr, len(attr), 0), "create_ruleset")
    for paths, access in ((ro, RO), (rw, ALL_FS)):
        for p in paths:
            try:
                pfd = os.open(p, os.O_PATH | os.O_CLOEXEC)
            except FileNotFoundError:
                continue
            a = access & FILE_ONLY if not os.path.isdir(p) else access
            rule = struct.pack("=Qi", a, pfd)  # struct landlock_path_beneath_attr is packed
            check(libc.syscall(SYS_ADD_RULE, fd, 1, rule, 0), f"add_rule {p}")
            os.close(pfd)
    check(libc.prctl(38, 1, 0, 0, 0), "no_new_privs")  # PR_SET_NO_NEW_PRIVS
    check(libc.syscall(SYS_RESTRICT, fd, 0), "restrict_self")
    os.close(fd)
    os.execvp(cmd[0], cmd)


if __name__ == "__main__":
    main(sys.argv[1:])
