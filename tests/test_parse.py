from datetime import UTC, datetime

from ingest.parse import detect_format, infer_level, make_template, parse_line, parse_lines, slugify

HDFS = "081109 203615 148 INFO dfs.DataNode$PacketResponder: PacketResponder 1 for block blk_38865049064139660 terminating"
APACHE = "[Sun Dec 04 04:47:44 2005] [error] mod_jk child workerEnv in error state 6"
SSH = "Dec 10 06:55:46 LabSZ sshd[24200]: Invalid user webmaster from 173.234.31.186"
BGL = ("- 1117838570 2005.06.03 R02-M1-N0-C:J12-U11 2005-06-03-15.42.50.675872 R02-M1-N0-C:J12-U11 RAS KERNEL "
       "INFO instruction cache parity error corrected")
ZK = ("2015-07-29 17:41:44,747 - INFO  [QuorumPeer[myid=1]/0:0:0:0:0:0:0:0:2181:FastLeaderElection@774] - "
      "Notification time out: 3200")
HADOOP = ("2015-10-18 18:01:47,978 INFO [main] org.apache.hadoop.mapreduce.v2.app.MRAppMaster: Created MRAppMaster "
          "for application appattempt_1445144423722_0020_000001")


def test_hdfs_line_to_row():
    e = parse_line(HDFS, "hdfs", 1, "hdfs")
    assert e.event_id == "hdfs-1"
    assert e.ts == datetime(2008, 11, 9, 20, 36, 15, tzinfo=UTC)
    assert e.level == "INFO"
    assert e.component == "dfs.DataNode$PacketResponder"
    assert e.message == "PacketResponder 1 for block blk_38865049064139660 terminating"
    assert e.template == "PacketResponder <*> for block blk_<*> terminating"


def test_apache_level_and_component():
    e = parse_line(APACHE, "apache", 7, "apache")
    assert (e.level, e.component) == ("ERROR", "mod_jk")
    assert e.ts == datetime(2005, 12, 4, 4, 47, 44, tzinfo=UTC)


def test_syslog_infers_level_and_host():
    e = parse_line(SSH, "openssh", 2, "syslog")
    assert (e.component, e.host, e.level) == ("sshd", "LabSZ", "WARN")
    assert "<IP>" in e.template


def test_bgl_hides_ground_truth_label():
    e = parse_line(BGL, "bgl", 1, "bgl")
    assert e.host == "R02-M1-N0-C:J12-U11" and e.component == "KERNEL" and e.level == "INFO"
    assert not e.message.startswith("-")


def test_zookeeper_and_hadoop():
    z = parse_line(ZK, "zk", 1, "zookeeper")
    assert (z.component, z.level, z.message) == ("FastLeaderElection", "INFO", "Notification time out: 3200")
    h = parse_line(HADOOP, "hadoop", 1, "hadoop")
    assert h.component == "MRAppMaster" and h.ts.microsecond == 978000


def test_detect_format():
    assert detect_format([HDFS] * 5) == "hdfs"
    assert detect_format([APACHE, APACHE]) == "apache"
    assert detect_format([SSH] * 3) == "syslog"
    assert detect_format(["2024-05-01T10:00:00Z ERROR payment-service: card declined"] * 3) == "iso"
    assert detect_format(["some random text", "more text"]) == "raw"


def test_unparseable_line_is_kept_raw():
    e = parse_line("totally free text failed badly", "x", 3, "hdfs")
    assert e.component == "unknown" and e.level == "ERROR" and e.raw == "totally free text failed badly"


def test_blank_lines_keep_numbering_and_event_ids_are_deterministic():
    lines = [HDFS, "", HDFS]
    a = [e.event_id for e in parse_lines(lines, "hdfs")]
    b = [e.event_id for e in parse_lines(lines, "hdfs")]
    assert a == b == ["hdfs-1", "hdfs-3"]


def test_syslog_year_rolls_over():
    lines = ["Dec 31 23:59:59 h sshd[1]: a", "Jan  1 00:00:01 h sshd[1]: b"]
    evs = list(parse_lines(lines, "s", year=2005))
    assert evs[0].ts.year == 2005 and evs[1].ts.year == 2006


def test_templates_group_similar_lines():
    a = make_template("Received block blk_123 of size 67108864 from /10.250.19.102")
    b = make_template("Received block blk_-999 of size 3 from /10.0.0.1")
    assert a == b


def test_infer_level_and_slugify():
    assert infer_level("kernel panic - not syncing") == "FATAL"
    assert infer_level("connection refused") == "ERROR"
    assert infer_level("session opened for user root") == "INFO"
    assert slugify("HDFS_2k.log") == "hdfs"
    assert slugify("My App (prod).log") == "my-app-prod"
