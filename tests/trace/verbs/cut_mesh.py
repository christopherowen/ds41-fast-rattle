#!/usr/bin/env python3
"""Prints the functions of ds41-fast's `ClusterMesh` that need no GPU, word by word, so that `original.cpp` can wrap a
class around them: `cut_mesh.py TREE`. Stops if one of them isn't found exactly once."""
import re, sys

tree = sys.argv[1]
def read(path): return open(f"{tree}/{path}").read()

def function(text, name, indent):
    """From the line that declares `name` to the brace that closes it, which stands at the same indent."""
    starts = [m.start() for m in re.finditer(rf"^{indent}(?:template <[^\n]*>\n{indent})?(?:bool|void) {name}\(", text,
        re.M)]
    if len(starts) != 1: sys.exit(f"{name}: found {len(starts)} times")
    return text[starts[0]:re.compile(rf"^{indent}}}\n", re.M).search(text, starts[0]).end()]

def struct(text, name):
    start = text.index(f"struct {name} {{")
    return text[start:text.index("};\n", start) + 3]

def between(text, first, last):
    """From the line that begins with `first` to the one that begins with `last`, without that one."""
    start, end = (re.search(rf"^{re.escape(each)}", text, re.M) for each in (first, last))
    if not start or not end or start.start() >= end.start(): sys.exit(f"{first}: not found before {last}")
    return text[start.start():end.start()]

mesh, net, wire = (read(f"src/engine/{f}") for f
    in ("06_cluster_mesh.cuh", "04_net_helpers.cuh", "05_ctrl_protocol.cuh"))
print("#ifdef DS41_CUT_HELPERS")
print(struct(net, "PeerEndpoint"))
print("inline " + between(net, "bool set_tcp_nodelay(", "inline uint64_t fnv1a_update("))
print(between(wire, "constexpr uint32_t kCtrlHandshakeMagic ", "enum StepCmdOp "))
print(struct(wire, "HandshakePacket"))
print("#else")
for name in (
    "connect_control_sockets", "control_ready_barrier", "startup_recv", "startup_send", "deregister_all_direct_slabs",
    "exchange_and_bind_direct_slabs", "exchange_and_agree_wire_thresholds", "hypercube_gather_disjoint_bf16", "hypercube_reducescatter_disjoint_bf16",
    "exchange_engram_sparse_a2a_268b", "hypercube_allgather_compact_268b", "hypercube_allreduce_argmax",
    "hypercube_allgather_host_small"):
    print(function(mesh, name, "    "))
print("#endif")
