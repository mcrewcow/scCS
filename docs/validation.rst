Validation evidence
===================

The :doc:`sensitivity analysis <tutorials/09_package_decision_reproduction>`
tests dynamical RNA velocity in pancreas and two velocity models in the
Schwann dataset. Each fit is assessed on its own graph. The deterministic
and dynamical Schwann fits use the same cells and neighbors, so their scores
can also be compared cell by cell.

Horizon, anchors and velocity model
-----------------------------------

Root Conditional Fate Affinity (CFA) was stable between effective horizons
64 and 128 and between anchor quantiles 0.85 and 0.95 across the three fits.
The deterministic and dynamical Schwann fits gave a mean CFA divergence of
0.015043 and a Signed Ordering Flux Spearman correlation of 0.951161.
The Future-Fate Specificity correlation of 0.742901 is descriptive.

On four complete validation graphs, independent fixed-point calculations
agreed with the scCS fate probabilities to within ``6e-11``. Signed Ordering
Flux agreed with an independent calculation using average ranks for ties.
These checks assess the numerical solution given a graph. Velocity estimation
requires separate biological checks.

Biological stress tests
-----------------------

The validation intentionally retained difficult dynamics:

* Beta was the clearest forward and fate-resolved pancreas branch.
* Alpha showed turning behavior.
* Delta was frequently retrograde and had non-sink-like late anchors.
* Epsilon showed mixed or loop-like motion.
* Schwann Gut remained annotation-coherent but strongly retrograde.

These patterns demonstrate why future identity and signed progression must be
reported independently.

Condition-scorer validation
---------------------------

In the simulated Schwann study, increasing transition weights toward chromaffin
cells (ChC) induced a positive shift in ChC affinity.

* The :doc:`two-group comparison <tutorials/04_schwann_pair_scorer>` gave
  an adjusted p-value of 0.00794 for the prespecified ChC outcome and 0.02381
  when testing all three fates together.
* The :doc:`three-group comparison <tutorials/06_schwann_multi_scorer>` gave
  an adjusted p-value of 0.0162 for the ChC omnibus test and 0.0041 for the
  planned control-to-high contrast.

These values measure recovery of a simulated effect. Treatment inference
requires :doc:`independent biological replicates <condition_inference>`.

Computational scope
-------------------

The :doc:`standard benchmark <tutorials/12_scalability_no_chunking>` requests
up to one million cells and labels its 200-million-cell rows
``NOT_REQUESTED``. The executed notebook records hardware, package version
and the sizes that actually ran.

An earlier high-memory run reported a 200-million-cell metric transform
and a 100-million-cell degree-4 sparse solve. Its 200-million-cell graph
solve was skipped for insufficient memory. The raw record of that run
is unavailable in this repository. Treat those numbers as historical.
Use :doc:`scalability` to collect new evidence on your own hardware.

The :doc:`executed notebooks <tutorials>` are available in the repository
and documentation. The installed package omits notebook media.
For the current test, documentation and distribution checks, see the
`scCS CI runs <https://github.com/mcrewcow/scCS/actions/workflows/python-package.yml>`_.
