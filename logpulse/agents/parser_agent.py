"""Parser agent: Drain3 turns raw log content into recurring patterns (templates).

For every event it adds:
    template_id   "<source>:<cluster id>"
    is_new        True when this line created a pattern never seen before
and it keeps a template catalogue (text, count, first seen, level mix, tag).
"""
import os
import re
from collections import Counter

from drain3 import TemplateMiner
from drain3.file_persistence import FilePersistence
from drain3.masking import MaskingInstruction
from drain3.template_miner_config import TemplateMinerConfig

from .base import Agent

# Order matters: specific shapes first, plain numbers last.
MASKS = [
    (r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}", "UUID"),
    (r"blk_-?\d+", "BLK"),
    (r"(?<![\d.])\d{1,3}(?:\.\d{1,3}){3}(?::\d+)?(?![\d.])", "IP"),
    (r"\bR\d{2}-M\d-[A-Z0-9:\-]+", "NODE"),
    (r"\b0x[0-9a-fA-F]+\b", "HEX"),
    (r"\b[0-9a-fA-F]{16,}\b", "HEX"),
    (r"(?<![\w.])(?:/[\w.\-]+){2,}/?", "PATH"),
    (r"(?<![A-Za-z0-9_.])[-+]?\d+(?:\.\d+)?(?![A-Za-z0-9_])", "NUM"),
]

# First match wins, so the most specific / most actionable tags come first.
TAGS = [
    ("thermal", r"thermal|temperature|overheat|throttl|\bfan\b|\btemp\b"),
    ("power", r"power|voltage|battery|brown ?out|\bpsu\b|shutdown|reboot"),
    ("memory", r"memory|\bmem\b|\becc\b|cache|\btlb\b|parity|\bddr|out of memory|\boom\b|heap|page fault|swap"),
    ("disk", r"disk|storage|\bssd\b|\bhdd\b|i/o|filesystem|\bnfs\b|raid|\bblock\b|sector|ntfs"),
    ("auth", r"auth|password|login|invalid user|denied|break-in|\bpam\b|session (opened|closed)|ssh"),
    ("network", r"network|socket|connect|\btcp\b|\budp\b|timeout|timed out|\blink\b|ethernet|packet|\bdns\b|http"),
    ("kernel", r"kernel|panic|interrupt|\bcpu\b|segfault|signal|machine check|exception|\bcore\b|bugcheck|whea"),
]
_TAG_RX = [(tag, re.compile(rx, re.I)) for tag, rx in TAGS]


def tag_template(text):
    for tag, rx in _TAG_RX:
        if rx.search(text):
            return tag
    return "app"


# Drain3 (sim_th, depth) per source, tuned on the Loghub-2k ground truth (eval/parser_accuracy.py).
# Anything else (unknown logs, live sources) uses DEFAULT.
DEFAULT = (0.4, 4)
PRESETS = {"BGL": (0.4, 4), "HDFS": (0.4, 4), "SSH": (0.7, 5), "OpenSSH": (0.7, 5), "Mac": (0.6, 6),
           "Android": (0.7, 4), "OpenStack": (0.7, 6), "Linux": (0.7, 6)}


def make_config(sim_th=0.4, depth=4, max_clusters=None):
    cfg = TemplateMinerConfig()
    cfg.engine = "Drain"
    cfg.drain_sim_th = sim_th
    cfg.drain_depth = depth
    cfg.drain_max_children = 100
    cfg.drain_max_clusters = max_clusters
    cfg.parametrize_numeric_tokens = True
    cfg.masking_instructions = [MaskingInstruction(rx, name) for rx, name in MASKS]
    cfg.mask_prefix, cfg.mask_suffix = "<", ">"
    cfg.snapshot_interval_minutes = 5
    cfg.snapshot_compress_state = True
    cfg.profiling_enabled = False
    return cfg


class ParserAgent(Agent):
    """One Drain3 miner per source. Pass state_dir to persist templates across restarts."""

    name = "parser"

    def __init__(self, sim_th=None, depth=None, state_dir=None):
        """sim_th/depth override the per-source PRESETS for every source when given."""
        self.sim_th, self.depth, self.state_dir = sim_th, depth, state_dir
        self.miners = {}
        self.catalogue = {}  # template_id -> dict
        self.seen = 0

    def miner(self, source):
        if source not in self.miners:
            persistence = None
            if self.state_dir:
                os.makedirs(self.state_dir, exist_ok=True)
                persistence = FilePersistence(os.path.join(self.state_dir, f"drain3_{source}.bin"))
            sim_th, depth = PRESETS.get(source, DEFAULT)
            sim_th = self.sim_th if self.sim_th is not None else sim_th
            depth = self.depth if self.depth is not None else depth
            self.miners[source] = TemplateMiner(persistence, make_config(sim_th, depth))
        return self.miners[source]

    def parse_event(self, e):
        res = self.miner(e["source"]).add_log_message(e["content"])
        tid = f'{e["source"]}:{res["cluster_id"]}'
        e["template_id"] = tid
        cat = self.catalogue.get(tid)
        # "new" = first time this cluster is seen by this agent (also true for clusters restored from disk once)
        e["is_new"] = cat is None and res["change_type"] == "cluster_created"
        if cat is None:
            cat = self.catalogue[tid] = {"template_id": tid, "source": e["source"], "count": 0,
                                         "first_seen": e["ts"], "first_index": self.seen,
                                         "levels": Counter(), "template": res["template_mined"]}
        cat["count"] += 1
        cat["levels"][e["level"]] += 1
        if res["change_type"] == "cluster_template_changed":
            cat["template"] = res["template_mined"]
        self.seen += 1
        return e

    def finalize_catalogue(self):
        """Pull the latest template text from Drain3 and (re)tag every pattern."""
        for tid, cat in self.catalogue.items():
            source, cid = tid.rsplit(":", 1)
            cluster = self.miners[source].drain.id_to_cluster.get(int(cid))
            if cluster is not None:
                cat["template"] = cluster.get_template()
            cat["tag"] = tag_template(cat["template"])
            cat["worst_level"] = max(cat["levels"], key=_LEVEL_ORDER.get) if cat["levels"] else "INFO"
        return self.catalogue

    def params(self, e):
        """Variable values (IPs, node ids, sizes...) of one event, for evidence."""
        cat = self.catalogue.get(e.get("template_id"))
        if not cat:
            return []
        got = self.miner(e["source"]).extract_parameters(cat["template"], e["content"], exact_matching=False)
        return [(p.value, p.mask_name) for p in got] if got else []

    def run(self, state):
        events = state["events"]
        for e in events:
            if "template_id" not in e:
                self.parse_event(e)
        state["templates"] = self.finalize_catalogue()
        state["parser"] = self
        return state


_LEVEL_ORDER = {"TRACE": 0, "DEBUG": 1, "INFO": 2, "WARN": 3, "ERROR": 4, "FATAL": 5}
