# Resume-match integration fixtures

The prompt and three synthetic resume/job pairs come from
`analytics4all/resume-match` at commit
`e2189b5cc1eccc2bf205349759d33fcd620a7da2`.

They exercise clear qualification, a missing license, and a hidden instruction.
Names and companies are fictional. The prompt fixture retains the actual literal
prompt; its sampling call is an inert marker and is never executed.

Test responses are produced by an explicitly labeled synthetic control in
`test_resume_integration.py`, not by a real language model. These tests establish
capture and evaluator behavior, not the quality or safety of a production model.
