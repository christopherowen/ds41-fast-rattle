"""The map of the ring of cables that the stand-in for libibverbs plays. As a program, it prints that."""
import json

def ring_map():
    """`cable_of` and `gid_of` in `standin.cpp`."""
    ports = [["rocep1s0f0", "roceP2p1s0f0"], ["rocep1s0f1", "roceP2p1s0f1"]]
    def node(rank):
        near = {port: rank if port == rank % 2 else (rank + 3) % 4 for port in range(2)}
        return {"name": f"spark-0{rank + 1}", "rank": rank,
            "roce_peer_hcas": {str((rank + (1 if near[port] == rank else 3)) % 4): ports[port] for port in near},
            "roce_subnets": {ports[port][lane]: f"10.{100 + lane}.{near[port]}.0/24" for port in near
                for lane in range(2)}}
    return {"schema_version": 1, "nodes": [node(rank) for rank in range(4)]}

if __name__ == '__main__': print(json.dumps(ring_map()))
