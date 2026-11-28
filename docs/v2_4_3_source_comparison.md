# Server and public source comparison

The [machine-readable comparison](../source_comparison.json) compares every file in the frozen server manifest. The public source manifest is [release_source_manifest.json](../release_source_manifest.json).

Core PHY execution was validated in a controlled NVIDIA H20 environment. The public distribution is separately validated for portable testing, replay, and dashboard functionality. The SDK and its libraries are obtained separately; historical raw reports are private. The BG research module is excluded pending rights review. Changes to investigation dispatch require separate qualification if that optional functionality is reinstated. Existing GPU baseline records are unchanged.

Different common files:
- `src/nr_ai_qa/dashboard/app.py`
- `src/nr_ai_qa/dashboard/release_snapshot.py`
- `src/nr_ai_qa/investigation/runner.py`
