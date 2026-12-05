"""A small knowledge base of past, resolved incidents for the `find_similar_incidents` tool.

The seed entries describe well-known failure patterns of the systems in the Loghub datasets. They are
written as illustrative post-mortems (not real tickets from any company). Every investigation a human
approves is added here too (source='investigation'), so the knowledge base grows with use.
"""

from __future__ import annotations

import psycopg

from app.config import get_settings
from app.models import embed_texts

SEED_INCIDENTS = [
    {
        "title": "HDFS DataNode fails while serving blocks to a client",
        "category": "network_error",
        "summary": "DataNodes logged 'Got exception while serving blk_... to /<ip>' warnings repeatedly; "
                   "reads of the affected blocks were slow and some retried on other replicas.",
        "root_cause": "The client closed the socket or the network path between DataNode and client dropped "
                      "mid-transfer (connection reset / broken pipe), so the DataNode aborted the block read.",
        "resolution": "Checked NIC errors and switch ports on the affected hosts, replaced a flapping cable, "
                      "confirmed block replicas were healthy with `hdfs fsck`.",
    },
    {
        "title": "HDFS block replication stuck after DataNode loss",
        "category": "storage_error",
        "summary": "NameNode kept asking DataNodes to replicate and delete blocks; under-replicated block count grew.",
        "root_cause": "A DataNode went offline (disk failure), leaving blocks under-replicated until the NameNode "
                      "re-replicated them to healthy nodes.",
        "resolution": "Decommissioned the failed DataNode, replaced the disk, let re-replication finish.",
    },
    {
        "title": "SSH brute-force attack against the gateway host",
        "category": "security_alert",
        "summary": "Hundreds of 'Failed password' and 'Invalid user' lines from a few external IPs within minutes, "
                   "plus 'POSSIBLE BREAK-IN ATTEMPT' reverse-mapping warnings.",
        "root_cause": "Automated password-guessing (brute force / dictionary attack) from external IP addresses "
                      "against root and common usernames.",
        "resolution": "Blocked the source IPs with fail2ban, disabled password authentication and root login, "
                      "moved to key-based auth.",
    },
    {
        "title": "Users locked out after PAM authentication failures",
        "category": "auth_failure",
        "summary": "pam_unix logged 'authentication failure' and 'check pass; user unknown' for legitimate users.",
        "root_cause": "Users typed wrong passwords / unknown usernames; PAM max-retries was reached and the "
                      "session was disconnected.",
        "resolution": "Reset the affected passwords and documented the correct login names.",
    },
    {
        "title": "Apache mod_jk workers in error state",
        "category": "config_error",
        "summary": "error_log filled with 'mod_jk child workerEnv in error state 6' after every child restart, "
                   "and 'jk2_init() Can't find child ... in scoreboard'.",
        "root_cause": "The mod_jk2 connector could not initialise its worker environment: a misconfigured "
                      "workers2.properties / scoreboard mismatch between Apache children and the Tomcat workers.",
        "resolution": "Fixed workers2.properties, aligned the shared-memory scoreboard file, restarted httpd cleanly.",
    },
    {
        "title": "Apache denies directory listing to clients",
        "category": "permission_denied",
        "summary": "'Directory index forbidden by rule' errors for client requests to /var/www/html/.",
        "root_cause": "Requests hit a directory with no index file while `Options -Indexes` forbids listings.",
        "resolution": "Added an index.html (or allowed indexes for that path); errors were expected scanner noise.",
    },
    {
        "title": "Blue Gene/L compute nodes hit data TLB error interrupts",
        "category": "hardware_error",
        "summary": "KERNEL FATAL 'data TLB error interrupt' lines on a set of compute nodes, followed by jobs dying.",
        "root_cause": "Kernel-level memory translation faults on the compute node (faulty memory or a bad "
                      "application memory access) that the kernel could not recover from.",
        "resolution": "Drained the node, ran memory diagnostics, replaced the node card; resubmitted jobs.",
    },
    {
        "title": "Blue Gene/L jobs fail to load the program image",
        "category": "config_error",
        "summary": "ciod logged 'Error loading <path>: invalid or missing program image' (No such file or directory, "
                   "Permission denied, Exec format error).",
        "root_cause": "Jobs were submitted with a wrong executable path, a binary without execute permission, "
                      "or a binary compiled for the wrong architecture.",
        "resolution": "Users fixed the job script paths, chmod +x, and rebuilt with the Blue Gene cross-compiler.",
    },
    {
        "title": "Lustre / NFS mount failures on I/O nodes",
        "category": "storage_error",
        "summary": "'Lustre mount FAILED' and 'NFS Mount failed ... retrying' on bglio nodes at boot.",
        "root_cause": "The I/O nodes could not reach the file servers during boot (storage network outage or "
                      "file server down), so the shared file system was unavailable to jobs.",
        "resolution": "Restored the storage network link, remounted, and rebooted the affected I/O nodes.",
    },
    {
        "title": "Hadoop MapReduce tasks fail with NoRouteToHostException",
        "category": "network_error",
        "summary": "Task attempts exited with 'java.net.NoRouteToHostException: No Route to Host' and the "
                   "ApplicationMaster logged 'ERROR IN CONTACTING RM' and repeated 'Retrying connect to server'.",
        "root_cause": "A worker machine lost network connectivity (network disconnection), so tasks could not "
                      "reach the ResourceManager / other nodes and failed after retries.",
        "resolution": "Restored the node's network interface; failed attempts were rescheduled on healthy nodes.",
    },
    {
        "title": "HDFS client cannot renew lease after DataNode pipeline failure",
        "category": "storage_error",
        "summary": "'Failed to renew lease for DFSClient ... Will retry shortly' repeated for minutes, with "
                   "'Error Recovery for block ... bad datanode' and 'DataStreamer Exception'.",
        "root_cause": "A DataNode in the write pipeline went down (machine down or disk full), so the client "
                      "could not complete writes or renew its lease with the NameNode.",
        "resolution": "Brought the DataNode back / freed disk space; the client recovered the pipeline.",
    },
    {
        "title": "ZooKeeper quorum loses connectivity between peers",
        "category": "network_error",
        "summary": "'Cannot open channel to N at election address', 'Connection broken for id', and "
                   "'Interrupted while waiting for message on queue' across the ensemble; leader re-election.",
        "root_cause": "Network connectivity between ZooKeeper servers on the election port (3888) was lost or a "
                      "peer was down, breaking the quorum and forcing leader election.",
        "resolution": "Restarted the failed peer and fixed the firewall rule blocking port 3888.",
    },
    {
        "title": "ZooKeeper client sessions expire",
        "category": "timeout",
        "summary": "'Expiring session 0x..., timeout of 10000ms exceeded' for many clients at once.",
        "root_cause": "Clients stopped heartbeating within the session timeout (long GC pauses or network "
                      "partition between clients and the server).",
        "resolution": "Tuned client GC, raised the session timeout, investigated the network partition.",
    },
    {
        "title": "Kerberos authentication failures on Linux services",
        "category": "auth_failure",
        "summary": "'Kerberos authentication failed' and 'Authentication failed from <host>: Permission denied "
                   "in replay cache code' for ftp/telnet logins.",
        "root_cause": "Clock skew / replay-cache permission problems on the host broke Kerberos ticket validation.",
        "resolution": "Synced time with NTP and fixed permissions on the replay cache directory.",
    },
    {
        "title": "Out-of-memory kills of a JVM service",
        "category": "out_of_memory",
        "summary": "java.lang.OutOfMemoryError: Java heap space, followed by the process exiting and restarting.",
        "root_cause": "The JVM heap was too small for the workload (or a memory leak), so allocation failed.",
        "resolution": "Raised -Xmx, fixed the leaking cache, added heap-usage alerts.",
    },
    {
        "title": "Application crash generating core dumps",
        "category": "process_crash",
        "summary": "Many 'generating core' lines and 'ciod: generated N core files for program' after a job start.",
        "root_cause": "The user application crashed (segmentation fault / illegal instruction) on every rank, "
                      "producing a core file per process.",
        "resolution": "Debugged the application with the core files; a bad compiler flag was removed.",
    },
]


def incident_text(inc: dict) -> str:
    return f"{inc['title']}. {inc['summary']} Root cause: {inc['root_cause']}"


def seed_incidents() -> int:
    vectors = embed_texts([incident_text(i) for i in SEED_INCIDENTS])
    with psycopg.connect(get_settings().database_url, autocommit=True) as conn:
        for inc, vec in zip(SEED_INCIDENTS, vectors, strict=True):
            conn.execute(
                """INSERT INTO incidents (title, summary, root_cause, resolution, category, source, embedding)
                   VALUES (%s, %s, %s, %s, %s, 'seed', %s::vector)
                   ON CONFLICT (title) DO NOTHING""",
                (inc["title"], inc["summary"], inc["root_cause"], inc["resolution"], inc["category"],
                 "[" + ",".join(map(str, vec)) + "]"))
    return len(SEED_INCIDENTS)
