# The first time on one Spark

**Nobody has done this yet.** These steps show on a single Spark what no computer without its GPU can: whether the driver
takes the kernels, and whether a mover starts there. They need no weights. The four Sparks come after that, in
[running.md](running.md).

Both tests ran in an emulated ARM64 computer with the Sparks' kernel (`7.0.0-1019-nvidia-64k`, pages of 64 KiB, io_uring
and a disk with ext4), with stand-ins for the driver and the network cards. So new on the Spark are the driver, the cards
and the processor.

## Before

- Nothing else may run on this Spark, and nobody may measure anything there. The second test takes nearly all memory.
- The engine that is there now has to be stopped for the second test. The first one needs about 1 GB.
- Nothing is installed or changed. All files go into `~/ds41-run`, and removing that folder undoes everything.

## 1. The files

| File | From | Size |
| :--- | :--- | ---: |
| `mover` | `tools/mover-arm64.sh`, with `CUDA_OXIDE_EMBED=cubin` | 66 MB |
| `try_kernels.py`, `try_one.py` | `tests/` | |
| `fake_pack.py` | `tests/trace/` | |
| `tables/engram_hash_meta_1214.bin`, `tables/engram_L1_rank0.bin`, `tables/engram_L14_rank0.bin` | ds41-fast's `pack/export_aux_tables_1214.py`, or made up by `tests/trace/engram/tables.sh` | 52 GB, or 430 MB |

The made-up tables are files with holes. `tar -S` keeps these:

```sh
tar -S -C TABLES -cf - engram_hash_meta_1214.bin engram_L1_rank0.bin engram_L14_rank0.bin | ssh SPARK 'mkdir -p ds41-run/tables && tar -C ds41-run/tables -xf -'
```

Then on the Spark, in `~/ds41-run`:

```sh
sha256sum mover                                             # has to be that of the build
uname -r; getconf PAGESIZE                                  # 65536
nvidia-smi --query-gpu=driver_version --format=csv,noheader # 580 or newer
ldd ./mover                                                 # libgcc_s, libm, libc, and none "not found"
ldconfig -p | grep -E 'libcuda.so.1|libibverbs.so.1'        # both
ls /usr/local/cuda/lib64/libcublasLt.so.13                  # or in the folder of DS41_CUDA_LIB_DIR
cat /proc/sys/kernel/io_uring_disabled                      # 0
free -g; df -h .                                            # 100 GB of memory available for the second test
ibv_devinfo -l                                              # rocep1s0f0 and roceP2p1s0f0
```

These only read, and take seconds.

## 2. Does the driver take the kernels?

```sh
timeout 180 python3 try_kernels.py ./mover
```

It should print `PASS: the driver took all kernels, in N seconds`. The emulated computer took 7 seconds, without a driver.

| Instead | What it means |
| :--- | :--- |
| `FAIL after ...` with a message about a set of kernels, and lines of the driver before it | The driver refuses machine code of CUDA 13.5. See [running.md](running.md#2-the-programs) about `cuda-compat-13-5` |
| It names a function that the driver doesn't have | The same, but it is the driver's library that is too old |
| `no CUDA-capable device`, or an error of `cuInit` | The GPU isn't free, or not visible to this user |

## 3. Does a mover start?

The pack has zeros for weights. It takes 22 MB on the disk, and 83 GB once it is loaded.

```sh
export LD_LIBRARY_PATH=/usr/local/cuda/lib64
python3 fake_pack.py rank0.ds41 0
timeout 1000 python3 try_one.py ./mover tables/engram_hash_meta_1214.bin tables rank0.ds41
```

It should print a line for each step, and `PASS` at the end:

OUTPUT

Loading takes longest: MINUTES

