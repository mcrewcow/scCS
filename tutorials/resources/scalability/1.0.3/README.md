# scCS 1.0.3 · 200 million synthetic cells

[measurements.csv](measurements.csv) collects the two completed timings. Each workload ran once in its own process under WSL2. The metric transform took 20.883 s and the graph solve took 2,020.084 s. Neither workload used chunking.

## Reading the records

- [run.json](run.json) and [status_200m.csv](status_200m.csv) describe the first attempt. The launcher ran the metric transform and skipped the graph because it required 128 GB free to start. That threshold was a launcher setting.
- [metric_transform_results.csv](metric_transform_results.csv) includes the time to generate four synthetic float32 probabilities per cell and calculate the scores. Reach fell below 0.000001 for 214 cells, leaving 199,999,786 with defined affinity. The [peak RSS](metric_transform_results.peak) is the process high-water mark. The before and after samples in the CSV can miss it.
- [graph_200m.json](graph_200m.json) records the separate successful run of `benchmarks.v08.run_dffp_200m_no_chunk`. The timer covers building the float64 sparse graph, setting the anchors and solving for three outcomes. The graph has four stored entries per row, including repeated entries on anchor rows. Each transient row gives one slot to each anchor and one to the next cell. The last row wraps to cell zero. This simple graph converges quickly. Other topologies can need more iterations.

The graph run used horizon 64, tolerance 10⁻⁶ and a limit of 500 iterations. The runner's memory check was disabled for this measurement. Neither timer includes checksum calculation, writing results, RNA velocity fitting or AnnData processing.

## Environment

The launcher recorded commit `fc188aa656aa0e5e23737d98f1a058be647d4a12` with an unchanged scCS package. The standalone graph record identifies scCS 1.0.3 and the same Python, NumPy, SciPy and platform versions. It does not independently record a commit.

WSL2 reported an Intel Core Ultra 9 285HX, 24 logical CPUs and 66.85 GB of memory. The runs used Python 3.12.13, NumPy 2.4.6 and SciPy 1.15.3. The launcher also recorded pandas 3.0.6. This environment differs from the standard notebook environment. Memory values are decimal GB. A post-run snapshot showed 64 GiB of configured swap. Peak swap usage during the solve was not recorded.

Use `python verify.py` here to check the records and the graph's expected residual and checksum without rerunning the benchmark.
