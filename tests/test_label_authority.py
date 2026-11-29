"""Gate-tuning ledger commands need the user's grant, and a refit cannot loosen a type far (docs/RESEARCH-2026-11-29.md)."""
from epistemic_monitor import authority
from epistemic_monitor.calibration import MAX_TAU_RISE, add_label, calibrate

CLI = 'python3 -I "/plugins/epistemic-monitor/bin/em-hook" ledger'


def _slash(args):
    return f"<command-name>/ledger</command-name>\n<command-args>{args}</command-args>"


def test_label_calibrate_mark_good_need_a_grant():
    for args in ("label toolu_X ok", "calibrate --min-labels 1", "calibrate", "mark-good s1"):
        cmd = f"{CLI} {args}"
        reason, _ = authority.check(cmd, "please fix the tests")
        assert reason and "tune the gate" in reason, args
        reason, granted = authority.check(cmd, _slash(args))
        assert reason is None and granted, args
        # a grant is good for one run
        assert authority.check(cmd, _slash(args), set(granted))[0], args


def test_agent_cannot_widen_a_granted_calibrate():
    assert authority.check(f"{CLI} calibrate --min-labels 1", _slash("calibrate"))[0]


def test_word_label_inside_an_argument_is_not_a_subcommand():
    assert authority.check(f'{CLI} add --type decision --statement "label the axes"', "x")[0] is None
    assert authority.check(f"{CLI} list", "x")[0] is None


def _labels(cfg, n, p, label="ok", tid=None):
    for i in range(n):
        add_label(cfg, {"tool_use_id": tid or f"t{i}", "label": label, "scores": {"C-0001": p},
                        "types": {"C-0001": "constraint"}})


def test_relabelling_one_call_is_one_sample(cfg):
    _labels(cfg, 12, 0.87, tid="toolu_same")
    cal = calibrate(cfg, [], min_labels=12)
    assert "constraint" not in cal.tau_by_type and "only 1 samples" in cal.details["constraint"]["reason"]


def test_last_label_per_call_wins(cfg):
    for i in range(12):
        add_label(cfg, {"tool_use_id": f"t{i}", "label": "ok", "scores": {"C-0001": 0.9}, "types": {"C-0001": "constraint"}})
        add_label(cfg, {"tool_use_id": f"t{i}", "label": "conflict", "scores": {"C-0001": 0.9}, "types": {"C-0001": "constraint"}})
    cal = calibrate(cfg, [], min_labels=12)
    assert cal.details["constraint"]["tp"] == 12 and cal.details["constraint"]["fp"] == 0


def test_fit_cannot_raise_tau_past_the_cap(cfg):
    _labels(cfg, 12, 0.93)   # every scored call "ok": the uncapped fit picks 0.95
    cal = calibrate(cfg, [], min_labels=12)
    default = cfg.get("gate", "tau_default", 0.75)
    assert cal.tau_by_type["constraint"] == round(default + MAX_TAU_RISE, 2)
    assert cal.details["constraint"]["capped_from"] == 0.95
    # lowering is never capped


def test_pre_tool_use_denies_an_ungranted_calibrate(cfg, tmp_path):
    from test_authority import _denied, _run, _transcript
    path = _transcript(tmp_path, "Fix the failing test.", meta_after=False)
    out = _run("pre_tool_use", {"tool_name": "Bash", "tool_input": {"command": f"{CLI} calibrate --min-labels 1"},
                                "transcript_path": path, "tool_use_id": "t1"}, cfg)
    assert _denied(out) and "tune the gate" in out["hookSpecificOutput"]["permissionDecisionReason"]
    path = _transcript(tmp_path, _slash("calibrate --min-labels 1"), meta_after=False)
    out = _run("pre_tool_use", {"tool_name": "Bash", "tool_input": {"command": f"{CLI} calibrate --min-labels 1"},
                                "transcript_path": path, "tool_use_id": "t2"}, cfg)
    assert not _denied(out)


def test_a_hand_written_calibration_file_is_clamped(cfg):
    import json
    from epistemic_monitor.calibration import load_calibration, provider_key
    cfg.ensure_dirs()
    cfg.calibration_path.write_text(json.dumps({"provider_key": provider_key(cfg), "tau_by_type": {"constraint": 0.95}}))
    assert load_calibration(cfg).tau("constraint", 0.75) == 0.85
    assert load_calibration(cfg).tau("constraint", 0.9) == 0.95


def test_labels_without_a_tool_call_are_ignored(cfg):
    for _ in range(30):
        add_label(cfg, {"label": "ok", "scores": {"C-0001": 0.9}, "types": {"C-0001": "constraint"}})
    assert "constraint" not in calibrate(cfg, [], min_labels=12).tau_by_type
