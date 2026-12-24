#!/usr/bin/env python3
"""Compares the parser of maps in `mover-ring/src/map.rs` with ds41-fast's.

    maps.py ORIGINAL PORTED [COUNT] [SEED]

Both programs get the same maps: good rings, rings with odd entries, and texts in which something was cut out, doubled
or changed. They must take the same ones, with the same result, and refuse the others with the same words. Texts with a
zero byte are the exception: ds41-fast cuts names and addresses off there, and the port refuses them."""
import collections, json, random, re, struct, subprocess, sys

count, seed = int(sys.argv[3]) if len(sys.argv) > 3 else 20000, int(sys.argv[4]) if len(sys.argv) > 4 else 1
r = random.Random(seed)
PORTS = [["rocep1s0f0", "roceP2p1s0f0"], ["rocep1s0f1", "roceP2p1s0f1"]]
NETS = ["10.1.1.0", "10.1.1.0/", "/24", "10.1.1.0/33", "10.1.1.0/024", "10.01.1.0/24", "10.1.1/24", "10.1.1.256/24",
    "10.1.1.0/-1", "10.1.1.0/2 4", " 10.1.1.0/24", "0.0.0.0/0", "255.255.255.255/32", "10.12.0.0/14", "::1/64",
    "10.1.1.0/24/2", "10.1.1.0/99999999999999999999", "10.1.1.0/" + 40 * "0" + "24", 24]

def ring():
    lanes, nodes = r.choice([2, 2, 2, 1]), []
    def net(low, lane, rank):
        return f"10.{[12, 23, 34, 14][low]}.{lane + 1}.{r.choice([0, 0, rank + 1])}/{r.choice([24] * 9 + [16, 31])}"
    for rank in range(4):
        after, before = (rank + 1) % 4, (rank + 3) % 4
        nodes.append({"name": f"spark-0{rank + 1}", "rank": rank, "head": rank == 0, "management_ip": "198.51.100.1",
            "roce_peer_hcas": {str(after): PORTS[0][:lanes], str(before): PORTS[1][:lanes]},
            "roce_subnets": {PORTS[port][lane]: net(low, lane, rank) for port, low in ((0, rank), (1, before))
                for lane in range(lanes)}})
    return {"schema_version": 1, "nodes": nodes}

def odd(ring):
    """One thing in one entry that a person could get wrong."""
    node = r.choice(ring["nodes"])
    peers, nets = node["roce_peer_hcas"], node["roce_subnets"]
    key, name = r.choice(list(peers)), r.choice(list(nets))
    def rename(where, old, new): where[new] = where.pop(old)
    r.choice([
        lambda: node.update(rank=r.choice([0, 1, 2, 3, 4, -1, 1.0, "1", None, True, 10 ** 12])),
        lambda: node.pop("rank"),
        lambda: ring["nodes"].remove(node),
        lambda: ring["nodes"].append(node),
        lambda: r.shuffle(ring["nodes"]),
        lambda: peers.pop(key),
        lambda: rename(peers, key, r.choice(["0", "1", "2", "3", "4", "01", "", " 1", "x"])),
        lambda: peers.update({str(r.randrange(4)): list(nets)[:len(peers[key])]}),
        lambda: peers[key].reverse(),
        lambda: peers[key].append(r.choice(list(nets))),
        lambda: peers[key].pop(),
        lambda: peers.update({key: name}),
        lambda: peers.update({key: [name]}),
        lambda: peers[key].append(7),
        lambda: nets.pop(name),
        lambda: rename(nets, name, r.choice(["", "mlx5_0", "ü\"\\/\n", "rocep1s0f0 "])),
        lambda: nets.update({name: r.choice(NETS)}),
        lambda: nets.update({name: r.choice(NETS)}),
        lambda: nets.update(eth0="10.9.9.0/24"),
        lambda: node.pop(r.choice(["roce_peer_hcas", "roce_subnets"])),
        lambda: node.update(roce_subnets=r.choice([{}, [], None, "x"])),
        lambda: node.update(roce_peer_hcas=r.choice([{}, [], 1])),
        lambda: ring.update(nodes=r.choice([[], {}, None, ring["nodes"][:3], [1], ["x"]])),
        lambda: ring.pop("nodes"),
        lambda: node.update(note="} ] \\ \" {"),
        lambda: ring.update(more={"nodes": []}),
    ])()

def written(ring):
    text = json.dumps(ring, indent=r.choice([None, 1, 2]), ensure_ascii=r.random() < 0.5,
        separators=r.choice([None, (",", ":"), (" ,\t", " :\r\n")]), sort_keys=r.random() < 0.2)
    # A key that is there twice, and whatever may come after the list.
    if r.random() < 0.1: text = text.replace('"rank"', f'"rank" : {r.randrange(5)} , "rank"', r.randrange(1, 4))
    if r.random() < 0.1: text = text.rstrip("}") + r.choice(["", "x", ",", "} trailing"])
    if r.random() < 0.05: text = text.replace("rocep1", "\\u0072ocep1", 1)
    return text.encode()

def broken(text):
    text = bytearray(text)
    for _ in range(r.choice([1, 1, 2, 4])):
        at, what = r.randrange(len(text) + 1), r.randrange(5)
        if what == 0: del text[at:at + r.choice([1, 1, 2, 30, 400])]
        elif what == 1: text[at:at] = r.choice([*'"\\{}[],: 0', "\xff", "\xe2\x82"]).encode("latin-1")
        elif what == 2: text[at:at + 1] = bytes([r.choice([*b'"\\{}[],: 0129a\n\t', r.randrange(256), 0])])
        elif what == 3: del text[at:]
        else: text[at:at] = text[at:at + r.randrange(60)]
    return bytes(text).replace(b"\1", b"")  # That byte ends an answer.

maps = []
for _ in range(count):
    made = ring()
    for _ in range(r.choice([0, 0, 1, 1, 1, 2, 3])):
        # A second oddity may find nothing left that it could change.
        try: odd(made)
        except (AttributeError, IndexError, KeyError, TypeError, ValueError): pass
    text = written(made)
    if r.random() < 0.4: text = broken(text)
    speeds = [n for _ in range(4) for n in (r.choice([0, 100, 199, 200, 400]), r.choice([0, 1500, 4199, 4200, 9000]))]
    maps.append((r.randrange(4) if r.random() < 0.99 else 4, text, speeds))
asked = b"".join(struct.pack("<10I", rank, len(text), *speeds) + text for rank, text, speeds in maps)
answers = []
for program in sys.argv[1:3]:
    said = subprocess.run([program], input=asked, stdout=subprocess.PIPE, check=True).stdout.split(b"\1")
    answers.append([part.decode(errors="replace").replace("DS41_SPARKNET_MAP", "the map") for part in said])
bad, zero, slow, why = 0, 0, 0, collections.Counter()
for (rank, text, _), one, two in zip(maps, *answers):
    if b"\0" in text and one != two: zero += 1; bad += "zero byte" not in two and "invalid CIDR" not in two; continue
    first = one if one.startswith("no") else "yes"
    why["taken" if first.startswith("yes") else re.sub(r"'.*?'|\d+|subnets: .*|\n.*", "", first, flags=re.S)] += 1
    slow += "cable between" in one or "neighbors;" in one
    if one != two:
        bad += 1
        if bad < 4: print(f"rank {rank}: {text!r}\nds41-fast: {one}\nported: {two}")
if not len(answers[0]) == len(answers[1]) == count + 1:
    bad += 1; print("answers are missing", len(answers[0]), len(answers[1]))
if len(sys.argv) > 5: print("\n".join(f"{n:7} {what}" for what, n in why.most_common()))
print(f"{count} maps: {why['taken']} taken, {slow} with cables that don't fit, {len(why) - 1} kinds of refusals, "
    f"{zero} with a zero byte that only one refuses. {bad} differ")
sys.exit(bad != 0)
