    log_interval: int = 20
    early_stop_patience: int = 3
    device: str = "cpu"
    out_dir: str = "runs/jagx-nano-2.6m"

    def to_dict(self) -> dict:
        return asdict(self)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2))
