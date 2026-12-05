"""Build the golden test set: questions with known root causes and evidence lines, from the Loghub data.

    python -m evals.build_golden        # needs the datasets loaded (python -m ingest.load)

Each spec anchors a question to a concrete entity found in the logs (a block id, an IP, a node, a task
attempt...). The evidence is the set of log lines that mention that entity and match the failure pattern;
the reference answer is written per failure pattern from the system's known behaviour. Output:
evals/golden.jsonl with {id, log_set, question, reference, category, evidence_event_ids, relevant_regex}.
Deterministic: entities are taken in log order, so re-running produces the same file.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

import psycopg

from app.config import ROOT, get_settings

OUT = ROOT / "evals" / "golden.jsonl"


@dataclass
class Spec:
    log_set: str
    pattern: str  # regex on message; group "e" = the entity the question is about
    question: str  # format with {e}
    reference: str  # format with {e}
    category: str
    n: int = 1


SPECS = [
    # HDFS
    Spec("hdfs", r"Got exception while serving (?P<e>blk_-?\d+)", "Why did the DataNode fail to serve block {e}?",
         "A DataNode's DataXceiver hit an exception while serving block {e} to a client, so the block transfer "
         "was aborted. The pattern points to network/socket failures between the DataNode and the reading "
         "client (connection reset) rather than a corrupt block.", "network_error", n=4),
    Spec("hdfs", r"(?P<e>\d+\.\d+\.\d+\.\d+):\d+:Got exception while serving",
         "Why is the DataNode at {e} logging exceptions while serving blocks?",
         "The DataNode at {e} repeatedly failed while sending blocks to clients (DataXceiver 'Got exception "
         "while serving'); the transfers were interrupted by network/socket errors on the client connections.",
         "network_error", n=2),
    # OpenSSH
    Spec("openssh", r"Invalid user (?P<e>\S+) from", "Why are there failed logins for the user '{e}'?",
         "The user '{e}' does not exist on the host; an external IP was trying common usernames, i.e. an "
         "automated brute-force/dictionary attack against sshd, and the attempts failed.", "security_alert", n=3),
    Spec("openssh", r"reverse mapping checking getaddrinfo for .* \[(?P<e>[\d.]+)\] failed - POSSIBLE BREAK-IN",
         "Why did sshd flag connections from {e} as a possible break-in attempt?",
         "The reverse DNS of {e} did not map back to the same address, which sshd flags as a POSSIBLE "
         "BREAK-IN ATTEMPT; the host was part of the brute-force login attempts against the server.",
         "security_alert", n=2),
    Spec("openssh", r"Failed password for root from (?P<e>[\d.]+)", "Why are root logins from {e} failing?",
         "{e} kept trying to log in as root with wrong passwords (many 'Failed password for root' lines): a "
         "password-guessing brute-force attack. The logins failed and PAM recorded authentication failures.",
         "auth_failure", n=3),
    Spec("openssh", r"(?P<e>Disconnecting: Too many authentication failures for root)",
         "Why did sshd disconnect clients with 'Too many authentication failures for root'?",
         "Clients exceeded the maximum number of authentication attempts for root in one connection during a "
         "brute-force attack, so sshd disconnected them.", "security_alert"),
    # Apache
    Spec("apache", r"(?P<e>mod_jk child workerEnv in error state \d+)", "Why is Apache logging '{e}'?",
         "Apache's mod_jk (jk2) connector failed to initialise its worker environment after child processes "
         "restarted: a mod_jk/workers2.properties configuration or scoreboard problem, so the Tomcat workers "
         "were unavailable to that child.", "config_error"),
    Spec("apache", r"jk2_init\(\) Can't find child (?P<e>\d+) in scoreboard",
         "Why could jk2_init not find child {e} in the scoreboard?",
         "mod_jk2's jk2_init could not find Apache child process {e} in the shared-memory scoreboard: the "
         "connector's scoreboard was out of sync with Apache's children (mod_jk configuration/scoreboard "
         "problem), and the worker went into an error state.", "config_error", n=2),
    Spec("apache", r"\[client (?P<e>[\d.]+)\] Directory index forbidden",
         "Why did Apache deny the request from client {e}?",
         "Client {e} requested a directory (/var/www/html/) without an index file and directory listing is "
         "forbidden by the server configuration (Options -Indexes), so Apache refused it.", "permission_denied", n=2),
    # BGL
    Spec("bgl", r"(?P<e>data TLB error interrupt)", "Why did compute nodes hit a data TLB error interrupt?",
         "The Blue Gene/L kernel on the compute node took fatal data TLB error interrupts (memory translation "
         "faults it could not recover from), pointing at faulty node hardware or a bad memory access.",
         "hardware_error"),
    Spec("bgl", r"Lustre mount FAILED : (?P<e>bglio\d+)", "Why did the Lustre mount fail on {e}?",
         "The I/O node {e} could not mount the Lustre file system (KERNEL FATAL 'Lustre mount FAILED'): the "
         "storage servers were unreachable during boot, so the shared file system was unavailable.",
         "storage_error", n=2),
    Spec("bgl", r"ciod: Error loading (?P<e>\S+): invalid or missing program image",
         "Why did the job fail to load {e}?",
         "ciod could not load the program image {e}: the executable path was wrong/missing, not executable "
         "(permission denied) or built for the wrong architecture (exec format error) - a job configuration "
         "error.", "config_error", n=2),
    Spec("bgl", r"(?P<e>data storage interrupt)", "What caused the data storage interrupts on the compute nodes?",
         "The compute-node kernel took fatal data storage interrupts (invalid storage access by the "
         "application or memory fault), killing the running job.", "storage_error"),
    Spec("bgl", r"(?P<e>Node card is not fully functional)", "Why is a node card reported as not fully functional?",
         "The service controller detected a node card that is not fully functional (hardware fault / VPD "
         "mismatch on the card), so nodes on it are unusable until the card is replaced.", "hardware_error"),
    # Hadoop
    Spec("hadoop", r"Task: (?P<e>attempt_\d+_\d+_m_\d+_\d+) - exited : java.net.NoRouteToHostException",
         "Why did task attempt {e} fail?",
         "Task attempt {e} exited with java.net.NoRouteToHostException: the worker machine lost its network "
         "route to the cluster (network disconnection), so the task could not reach other nodes and failed.",
         "network_error", n=2),
    Spec("hadoop", r"(?P<e>ERROR IN CONTACTING RM)", "Why is the MapReduce ApplicationMaster logging 'ERROR IN CONTACTING RM'?",
         "The ApplicationMaster could not reach the YARN ResourceManager and kept retrying the connection "
         "('Retrying connect to server'): a network disconnection between the node and the ResourceManager.",
         "network_error"),
    Spec("hadoop", r"(?P<e>Failed to renew lease)", "Why is the DFS client failing to renew its lease?",
         "The HDFS client could not renew its lease with the NameNode for hundreds of seconds because the "
         "node lost connectivity / its write pipeline failed (bad datanode), leaving writes stuck.",
         "storage_error"),
    Spec("hadoop", r"Error Recovery for block (?P<e>BP-[\d.-]+:blk_\d+_\d+)",
         "Why did HDFS start error recovery for block {e}?",
         "A DataNode in the write pipeline for block {e} failed ('bad datanode', DataStreamer/ResponseProcessor "
         "exceptions), so the client started pipeline error recovery for the block.", "storage_error"),
    # Zookeeper
    Spec("zookeeper", r"Cannot open channel to (?P<e>\d+) at election address",
         "Why can't this ZooKeeper server open a channel to server {e}?",
         "The server could not connect to peer {e} on its leader-election port (3888): that peer was down or "
         "unreachable over the network, breaking the quorum connections.", "network_error"),
    Spec("zookeeper", r"Expiring session (?P<e>0x[0-9a-f]+), timeout",
         "Why was ZooKeeper session {e} expired?",
         "Session {e} expired because the client stopped heartbeating within the session timeout (10000 ms), "
         "e.g. a client crash, long pause or network partition.", "timeout", n=3),
    Spec("zookeeper", r"(?P<e>ZooKeeperServer not running)", "Why are client connections closed with 'ZooKeeperServer not running'?",
         "Clients connected while the ZooKeeper server was not serving (it had lost quorum / was restarting or "
         "in leader election), so it closed their sessions with java.io.IOException: ZooKeeperServer not running.",
         "process_crash"),
    Spec("zookeeper", r"Connection broken for id (?P<e>\d+)", "Why is the connection to ZooKeeper peer {e} breaking?",
         "The quorum connection to peer {e} kept breaking (Connection broken, Interrupted while waiting for "
         "message, send worker leaving): network problems or the peer restarting.", "network_error"),
    # Linux
    Spec("linux", r"authentication failure;.*rhost=(?P<e>[\w.-]+)\s+user=root",
         "Why are there root authentication failures from {e}?",
         "{e} repeatedly failed PAM authentication for root over ssh: a remote password-guessing (brute-force) "
         "attack.", "auth_failure", n=2),
    Spec("linux", r"(?P<e>ALERT exited abnormally with \[1\])", "Why did logrotate report 'ALERT exited abnormally'?",
         "The daily logrotate cron job exited with status 1 (a rotation script failed), so logrotate raised "
         "'ALERT exited abnormally with [1]'.", "process_crash"),
    Spec("linux", r"(?P<e>Kerberos authentication failed)", "Why is klogind reporting Kerberos authentication failures?",
         "klogind rejected remote logins because Kerberos authentication failed (bad tickets / replay-cache "
         "or clock problems), alongside 'Authentication failed ... Permission denied in replay cache code'.",
         "auth_failure"),
]


def build() -> list[dict]:
    rows = []
    with psycopg.connect(get_settings().database_url) as conn:
        for spec in SPECS:
            pat = re.compile(spec.pattern)
            events = conn.execute("SELECT event_id, message FROM log_events WHERE log_set = %s ORDER BY line_no",
                                  (spec.log_set,)).fetchall()
            if not events:
                raise SystemExit(f"log set '{spec.log_set}' not loaded; run python -m ingest.load first")
            entities: dict[str, list[str]] = {}
            for eid, msg in events:
                m = pat.search(msg)
                if m:
                    entities.setdefault(m.group("e"), []).append(eid)
            for ent, ids in list(entities.items())[: spec.n]:
                rows.append({
                    "id": f"{spec.log_set}-{len(rows) + 1:02d}",
                    "log_set": spec.log_set,
                    "question": spec.question.format(e=ent),
                    "reference": spec.reference.format(e=ent),
                    "category": spec.category,
                    "evidence_event_ids": ids[:5],
                    # any log line matching this regex is relevant to the question (used for precision/MRR)
                    "relevant_regex": re.sub(r"\(\?P<e>[^()]*(?:\([^()]*\)[^()]*)*\)", lambda _m, x=ent: re.escape(x),
                                             spec.pattern, count=1),
                })
    OUT.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return rows


if __name__ == "__main__":
    rows = build()
    print(f"wrote {len(rows)} questions to {OUT}")
