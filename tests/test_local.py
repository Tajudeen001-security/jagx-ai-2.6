from jagx.local import hardware_report

def test_hardware_report_has_portable_fields(monkeypatch):
    monkeypatch.setattr("jagx.local.available_memory_gib", lambda: 8.0)
    report = hardware_report()
    assert report["available_memory_gib"] == 8.0
    assert report["cpu_threads"] >= 1
    assert "entry-level" in report["profile"]
    assert "checkpoint_exists" in report
    assert "tokenizer_exists" in report

def test_hardware_report_handles_unknown_memory(monkeypatch):
    monkeypatch.setattr("jagx.local.available_memory_gib", lambda: None)
    report = hardware_report()
    assert report["available_memory_gib"] is None
    assert "unknown" in report["profile"]
