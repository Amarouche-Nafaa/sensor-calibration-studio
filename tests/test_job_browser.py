from temperature_calibration.job_browser import discover_local_jobs


def test_discover_local_jobs_lists_metrics_folders_newest_first(tmp_path) -> None:
    old_job = tmp_path / "old_job"
    new_job = tmp_path / "new_job"
    for folder in (old_job, new_job):
        folder.mkdir()
        (folder / "metrics.json").write_text("{}", encoding="utf-8")
        (folder / "job_config.yaml").write_text("measurement: {}", encoding="utf-8")
    (new_job / "MODEL_CARD.md").write_text("# Model", encoding="utf-8")

    jobs = discover_local_jobs(tmp_path)

    assert {job.folder.name for job in jobs} == {"old_job", "new_job"}
    new_record = next(job for job in jobs if job.folder.name == "new_job")
    assert "MODEL_CARD.md" in new_record.artifacts


def test_discover_local_jobs_returns_empty_for_missing_root(tmp_path) -> None:
    assert discover_local_jobs(tmp_path / "absent") == []


def test_saved_job_browser_discovers_standalone_interactive_diagnostics(tmp_path) -> None:
    job = tmp_path / "completed_job"
    job.mkdir()
    (job / "metrics.json").write_text("{}", encoding="utf-8")
    reports = [
        "interactive_time_series.html",
        "interactive_residuals_over_time.html",
        "interactive_absolute_error_distribution.html",
        "interactive_training_support.html",
    ]
    for report_name in reports:
        (job / report_name).write_text("<html><body>interactive diagnostics</body></html>", encoding="utf-8")

    records = discover_local_jobs(tmp_path)

    assert len(records) == 1
    assert set(reports).issubset(records[0].artifacts)
    assert records[0].path_for("interactive_time_series.html") == job / "interactive_time_series.html"
