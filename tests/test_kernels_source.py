"""The CUDA sources ship with the package and define the kernels the CLI launches."""

from forge_bench.kernels import source


def test_kernel_sources_exist():
    for name, funcs in {
        "saxpy": ["saxpy", "saxpy_grid_stride"],
        "divergence": ["branch_uniform", "branch_warp_aligned", "branch_divergent"],
        "strided": ["strided_read"],
        "occupancy": ["read_sum"],
        "memory_probe": ["probe_read"],
        "spin": ["spin"],
    }.items():
        src = source(name)
        for f in funcs:
            assert f"void {f}(" in src
