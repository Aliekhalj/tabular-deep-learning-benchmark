from pathlib import Path

import pytest

from tabular_benchmark.analysis.project_plots import generate_project_plots


@pytest.mark.skipif(
    not Path("results/analysis_phase3/noise_per_dataset.csv").is_file(),
    reason="requires the local Phase 3 analysis artifact bundle",
)
def test_combined_project_plots_generate_png_pdf_and_index(tmp_path):
    outputs = generate_project_plots(Path("results"), tmp_path / "plots")

    assert len(outputs) == 32
    assert all(path.is_file() and path.stat().st_size > 1000 for path in outputs)
    assert (tmp_path / "plots" / "README.md").is_file()
    assert len(list((tmp_path / "plots").glob("*.png"))) == 16
    assert len(list((tmp_path / "plots").glob("*.pdf"))) == 16

