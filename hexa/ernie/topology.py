"""Build an MLX hostfile from reciprocal Thunderbolt port UUIDs."""
from concurrent.futures import ThreadPoolExecutor
from itertools import permutations
import json
import os
from pathlib import Path
import re
import shlex
import subprocess


def ssh():
    configured = os.environ.get("ERNIE_SSH")
    if configured:
        return configured
    shim = Path.home() / "ernie-mlx/bin/ssh"
    return str(shim if shim.is_file() else Path(__file__).with_name("ssh"))


def remote_shell(host, command, **kwargs):
    """Run a home-relative shell command on the local leader or an SSH worker."""
    args = ["/bin/sh", "-c", command] if host == "127.0.0.1" else [
        ssh(), "-o", "BatchMode=yes", host, command]
    return subprocess.run(args, cwd=Path.home(), check=True, **kwargs)


def on(host, *args, timeout=20):
    command = list(args) if host == "127.0.0.1" else [
        ssh(), "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", host, shlex.join(args)]
    res = subprocess.run(command, text=True, capture_output=True, timeout=timeout)
    if res.returncode:
        raise ValueError(f"{host}: {(res.stdout + res.stderr).strip() or res.returncode}")
    return res.stdout


def inventory(host, link_local_rdma=False):
    if not re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.@:%-]*", host):
        raise ValueError(f"Invalid SSH destination {host!r}")
    hw = on(host, "networksetup", "-listallhardwareports")
    ifaces = dict(re.findall(r"Hardware Port: Thunderbolt (\d+)\nDevice: (\w+)", hw))
    ip_ifaces = set()
    if link_local_rdma:
        # Bridge members can have a verbs GID even without an IP on the BSD interface.
        verbs = on(host, "/usr/bin/ibv_devinfo", "-v")
        for block in re.split(r"(?m)^hca_id:\s*rdma_", verbs)[1:]:
            if re.search(r"(?m)^\s*state:\s*PORT_ACTIVE", block) and re.search(
                    r"(?im)^\s*GID\[\s*\d+\]:\s*fe[89ab][0-9a-f]:", block):
                ip_ifaces.add(block.splitlines()[0].strip())
    else:
        iface = None
        for line in on(host, "/sbin/ifconfig", "-a").splitlines():
            if line and not line[0].isspace():
                iface = line.split(":", 1)[0]
            elif line.lstrip().startswith("inet "):
                ip_ifaces.add(iface)
    profile = json.loads(on(host, "system_profiler", "-json", "SPThunderboltDataType"))
    ports = {}
    for bus in profile["SPThunderboltDataType"]:
        uuid = bus.get("domain_uuid_key")
        tag = str(bus.get("receptacle_1_tag", {}).get("receptacle_id_key"))
        if uuid and ifaces.get(tag) in ip_ifaces:
            peers = {d["domain_uuid_key"] for d in bus.get("_items", []) if d.get("domain_uuid_key")}
            ports[uuid] = (f"rdma_{ifaces[tag]}", peers)
    if "enabled" not in on(host, "rdma_ctl", "status").lower().split():
        raise ValueError(f"{host}: Thunderbolt RDMA is disabled")
    return ports


def hostfile(names, inventories):
    owners = {}
    for i, ports in enumerate(inventories):
        for uuid in ports:
            if uuid in owners:
                raise ValueError(f"{names[i]} and {names[owners[uuid]]} report the same port UUID")
            owners[uuid] = i
    n = len(names)
    matrix = [[None] * n for _ in names]
    for i, ports in enumerate(inventories):
        for uuid, (iface, peers) in sorted(ports.items()):
            for peer in sorted(peers):
                j = owners.get(peer)
                if j is not None and i < j and matrix[i][j] is None:
                    remote_iface, reverse_peers = inventories[j][peer]
                    if uuid in reverse_peers:
                        matrix[i][j] = iface
                        matrix[j][i] = remote_iface
    for i, name in enumerate(names):
        print(f"{name} ↔ " + ", ".join(names[j] for j in range(n) if matrix[i][j]))
    for tail in permutations(range(1, n)):
        ring = (0, *tail)
        if all(matrix[i][ring[(k+1) % n]] for k, i in enumerate(ring)):
            # JACCL contacts ips[0] of rank zero only. Workers reach its loopback using SSH forwards.
            return [{"ssh": names[i], "ips": ["127.0.0.1"], "rdma": [matrix[i][j] for j in ring]} for i in ring]
    raise ValueError("No reciprocal Thunderbolt ring visits every host. Check the links above and run discovery again.")


def discover(args):
    names = args.hosts
    if names[0] != "127.0.0.1" or len(set(names)) != len(names) or not 2 <= len(names) <= 8:
        raise ValueError("Provide 2–8 distinct hosts, with the local leader 127.0.0.1 first")
    with ThreadPoolExecutor(max_workers=len(names)) as pool:
        jobs = [pool.submit(inventory, h, getattr(args, "link_local_rdma", False)) for h in names]
        data, failures = [], []
        for name, job in zip(names, jobs):
            try:
                data.append(job.result())
            except (OSError, ValueError, subprocess.TimeoutExpired) as e:
                failures.append(f"{name}: {e}")
    if failures:
        raise ValueError("\n".join(failures))
    hosts = hostfile(names, data)
    # Never replace a known-good production hostfile during incomplete discovery.
    path = Path(args.output)
    with path.open("x") as f:
        json.dump(hosts, f, indent=2)
        f.write("\n")
    print(f"Wrote {path}. Prepare and deploy these rank numbers:")
    for i, item in enumerate(hosts):
        print(f"  {i}  {item['ssh']}")


def backend(hosts):
    n = len(hosts)
    if not 2 <= n <= 8 or hosts[0]["ssh"] != "127.0.0.1" or hosts[0]["ips"][0] != "127.0.0.1":
        raise ValueError("Expected a local leader with a loopback coordinator and 2–8 ranks")
    if any(not re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.@:%-]*", h["ssh"]) for h in hosts):
        raise ValueError("Invalid SSH destination in hostfile")
    if len({h["ssh"] for h in hosts}) != n:
        raise ValueError("A physical hostfile needs a distinct SSH destination for each rank")
    for i, h in enumerate(hosts):
        row = h.get("rdma", [])
        if (len(row) != n or row[i] is not None or
                any(not row[j] for j in ((i-1) % n, (i+1) % n))):
            raise ValueError(f"Rank {i} lacks both verified ring neighbors; run discover")
    return "jaccl" if all(h["rdma"][j] for i, h in enumerate(hosts) for j in range(n) if i != j) else "jaccl-ring"
