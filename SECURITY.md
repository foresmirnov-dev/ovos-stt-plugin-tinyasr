# Security Policy

## Reporting a Vulnerability

Please report security vulnerabilities privately using GitHub Security Advisories (**Security → Advisories → Report a vulnerability**) on this repository instead of opening a public issue.

## Scope & Deployment Guidance

- This plugin loads native model files and `libtinyasr.so.0` from local disk only; never point `model_dir` or `lib_path` at untrusted shared directories.
- Report issues with upstream `libtinyasr` / `silero_vad.onnx` directly to their respective projects.
