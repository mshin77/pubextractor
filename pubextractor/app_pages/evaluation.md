# Agreement

Export → Agreement compares extracted values with a second coder.

1. Download the Coding sheet.
2. The second coder fills `coded_value`, or leaves it blank for not found. Category fields offer a
   dropdown of the codebook values. For a multi-choice field, separate the choices with `;`, in any
   order.
3. Upload it to see agreement per field. A multi-choice field also gets one row per choice
   (`tools: tablet`), comparing whether each coder picked it (Liu & Sun, 2023).

Uploaded decisions are applied only when every corrected category value is one of the codebook values.

| Measure | Fields |
|---|---|
| Agreement % | all |
| Cohen's kappa | categorical |
| ICC(2,1) (Shrout & Fleiss, 1979) | numeric |
| Mean absolute error | numeric |
| Hallucinations and omissions (Jansen et al., 2026) | all |
