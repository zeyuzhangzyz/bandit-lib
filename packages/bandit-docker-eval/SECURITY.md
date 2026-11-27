# Security Policy

## Supported Versions

Only the latest minor release line receives security updates.

| Version | Supported |
|---|---|
| 0.2.x   | ✅ |
| < 0.2   | ❌ |

## Reporting a Vulnerability

Please **do not** open public GitHub issues for security-sensitive problems.

Instead, open a
[private security advisory](https://github.com/zeyuzhangzyz/bandit-lib/security/advisories/new)
on GitHub, or contact the maintainer directly via the email address listed
in their GitHub profile.

Include:

- a description of the issue,
- steps to reproduce (ideally a minimal runnable case),
- the commit / tag / Docker image digest you observed the issue on,
- any relevant logs with secrets redacted.

We aim to acknowledge reports within 5 business days and triage within 14
days. Fixes for valid reports will be released as patch versions on the
supported minor line.

## Scope

The evaluation arena itself (`src/bandit_docker_eval/`) and the shipped
Dockerfiles are in scope. Issues in plug-in algorithms registered at
runtime are out of scope — please report those to the owner of the agent
package.

The Docker images enforce `--cpus`, `--memory`, and `OMP_NUM_THREADS` caps
for *fairness*, not as a security sandbox. Do not treat the container as a
trust boundary for running untrusted code.
