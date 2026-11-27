# Security Policy

## Supported Versions

| Version | Supported |
|---------|-----------|
| 0.2.x   | Yes       |
| < 0.2   | No        |

## Reporting a Vulnerability

**Please do not open a public GitHub issue for security vulnerabilities.**

To report a security issue:

Open a **GitHub private security advisory** on this repository
(navigate to the repo's *Security* tab, then *Advisories* > *New draft advisory*).

### What to Include

- A description of the vulnerability and its potential impact
- Steps to reproduce (proof-of-concept script or minimal example)
- The version(s) affected
- Any suggested mitigations or fixes, if known

### Response Expectations

- Acknowledgement within **7 days**
- Triage and severity assessment within **14 days**
- A fix or a mitigation plan within **30 days** for confirmed vulnerabilities

---

## Scope

bandit_lib is a research-focused machine learning library. It:

- **does not** handle authentication, user credentials, or personally identifiable information
- **optionally** runs a local-only HTTP dashboard server (bound to `127.0.0.1` by default, not intended for public exposure)
- **does not** execute untrusted code from user input by default

Vulnerabilities in third-party dependencies (`numpy`, `networkx`, `matplotlib`, `pyyaml`) should be reported to the respective upstream projects.
