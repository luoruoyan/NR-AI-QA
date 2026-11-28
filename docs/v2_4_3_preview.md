# V2.4.3 release candidate — incomplete

The V2 Dashboard uses an offline sanitized replay snapshot and needs neither H20, Docker nor an API key. The candidate includes V2 coverage, investigation and regression source, while excluding the NVIDIA SDK, private raw GPU data and a BG diagnostic pending redistribution-rights review. The BG diagnostic and historical-evidence-dependent workflows are therefore not fully reproducible from this candidate.

On the private server, `v243-final-b3` and `v243-final-b4` were each qualified under the core policy and compared COMPARABLE_EXACT / COMPARABLE_PASS. These outcomes do not establish that the differing public package or a real product change has been qualified. Portable regression/Dashboard host tests passed 132 with 8 historical tests deselected; a broader public-workspace run had 27 failures and 12 errors from missing private historical reports.

V2.4.2 remains PARTIAL. BG-R067 is a known component discrepancy with unresolved full-path impact. Controlled noise BLER remains inconclusive. TDL/CDL and candidate reviews remain open. These observations do not constitute a 3GPP conformance certificate or confirmed NVIDIA product fix. Snapshot source paths identify private evidence; source reports are not in this public candidate. The root project license and third-party rights remain to be confirmed.
