# Public test audit

The first broad isolated run had 27 failures and 12 setup errors. The [node-by-node audit](../public_test_failure_audit.json) records each original node and cause. Six transport tests now load public configuration directly; 33 nodes with historical evidence requirements are marked `historical_evidence`, in addition to eight already marked. The clean public-copy run reports [207 passed, 41 deselected, zero failed/errors](../public_test_results.json). Deselected tests are not described as passes.
