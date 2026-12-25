"""
Sync script.
"""
import os
import time
import sys
import numpy as np
from shlex import quote


MAIN_PROCESS_ENV_NAME = "IS_MAIN_PROCESS"


def get_metas(paths):
    """
    get_metas
    """
    buffer_size = int(os.getenv("BUFFER_SIZE", 1 * 1024 * 1024 * 1024))
    metas = [buffer_size]
    for path in paths:
        assert os.path.exists(path), f"{path} does not exists"
        assert os.path.isfile(path), f"Only file is supported, but got {path}"
        fullpath = os.path.abspath(path)
        with open(fullpath, "rb") as f:
            f.seek(0, os.SEEK_END) 
            size = f.tell()
        metas.extend([size, fullpath])
    return metas


def sync_single_file(path, size, buffer_size):
    """
    sync_single_file
    """
    from mpi4py import MPI
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank() 
    n = (size + buffer_size - 1) // buffer_size
    dtype = np.uint8

    if rank == 0:
        mode = "rb"
    else:
        dirname = os.path.dirname(path)
        os.makedirs(dirname, exist_ok=True)
        mode = "wb"

    start_t = time.time()
    with open(path, mode) as f:
        for i in range(n):
            start = i * buffer_size
            end = min((i + 1) * buffer_size, size)
            valid_len = end - start
            if rank == 0:
                arr = np.fromfile(f, dtype=dtype, count=valid_len) 
                arr = arr.reshape([valid_len])
            else:
                arr = np.empty([valid_len], dtype=dtype)

            comm.Bcast(arr, root=0)
            if rank != 0:
                arr.tofile(f)
    end_t = time.time()
    if rank == 0:
        print(f"Sync time cost: {end_t - start_t} s")
                

def sync_file_child(): 
    """
    sync_file_child
    """
    metas = sys.argv[1:]
    buffer_size = int(metas[0])
    assert (len(metas) - 1) % 2 == 0
    n = (len(metas) - 1) // 2

    paths = []
    sizes = []
    metas = metas[1:]
    for i in range(n):
        sizes.append(int(metas[2 * i]))
        paths.append(metas[2 * i + 1])

    for path, size in zip(paths, sizes): 
        sync_single_file(path, size, buffer_size)


def sync_file_main(paths):
    """
    sync_file_main
    """
    world_size = int(os.getenv("PADDLE_TRAINERS_NUM", "1"))
    if world_size <= 1:
        return

    metas = get_metas(paths)
    mpirun_exe = os.getenv("MPIRUN", "mpirun")
    cmd = [mpirun_exe, "-x", f"{MAIN_PROCESS_ENV_NAME}=0", sys.executable, sys.argv[0]] + list([str(m) for m in metas]) 
    cmd = [quote(c) for c in cmd]
    cmd = " ".join(cmd)
    print(f"Command: {cmd}")

    os.environ[MAIN_PROCESS_ENV_NAME] = "0"
    try:
        exitcode = os.system(cmd)
        assert exitcode == 0, f"exit code {exitcode}"
    finally:
        del os.environ[MAIN_PROCESS_ENV_NAME]


def sync_file(args):
    """
    sync_file
    """
    is_main_process = os.getenv(MAIN_PROCESS_ENV_NAME)
    assert is_main_process in [None, "0"], f"You should not set {MAIN_PROCESS_ENV_NAME} manually"
    if is_main_process is None:
        assert args[0] == "file", "Only support sync file"
        sync_file_main(args[1:])
    else:
        sync_file_child()


if __name__ == "__main__":
    sync_file(sys.argv[1:])

