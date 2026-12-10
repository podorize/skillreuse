# MSR 2027 Mining Challenge draft

`main.tex` is an anonymous IEEE submission draft derived from the class report in `../draft/`. `feature_rationale.md` maps the 27 measured attributes to primary literature and `review.md` records the critical audit. The bibliography retains all 36 works from the class report, adds seven research/dataset sources and a citation for the AI-assistance disclosure. The manuscript cites 20 relevant entries.

Compile from this directory in a complete LaTeX installation with `tectonic -X compile main.tex` or your usual IEEEtran build. `IEEEtran.cls` v1.8b and `IEEEtran.bst` v1.14 come from the CTAN distribution at <https://mirrors.mit.edu/CTAN/macros/latex/contrib/IEEEtran/> and retain their original LPPL headers. The current local Tectonic cache is missing IEEE font resources, so it cannot generate the submission PDF. The conference requires `IEEEtran` 10pt conference format, at most four pages of paper and one additional page of references, a separate ethical-considerations section, and double-anonymous review. The abstract is due December 18 and the paper December 23, 2026 (AoE). See <https://2027.msrconf.org/track/msr-2027-mining-challenge>.

Before submission:

1. Inspect the typeset page count and layout; do not change IEEE margins or font to fit. Diagnostic XDV output with substitute fonts occupies four pages total and resolves all 20 citations, but is not a submission PDF.
2. Review the methods and claims against `../../results/` and `../protocol.md`, especially the post-hoc popularity control and the meaning of a dated occurrence.
3. Prepare an anonymous replication artifact. The current public project and class report identify authors, so do not link them from a double-anonymous submission. Screen derived data and GitHub paths for personal identifiers and licensing issues.
4. Confirm references, title, author list, AI-assistance disclosure and publication status with collaborators. Add the artifact location only after anonymity is addressed.
5. Proofread the English and the rendered PDF, then register the abstract and submit through the challenge paper portal. The conference's proposal portal is a different URL.
