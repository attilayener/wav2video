# Security Policy

## Supported Versions

The latest commit on the `main` branch and tagged releases (`v0.1.0+`) are actively maintained with security updates.

## Reporting a Vulnerability

If you discover a security vulnerability (for example: command injection in media paths, unsafe subprocess handling, or accidental credential exposure), please **do not** open a public issue with exploit details.

Instead, report it privately via **GitHub Security Advisories** (`Security` tab $\rightarrow$ `Report a vulnerability`) or contact the repository maintainer directly.

Please include:
- A clear description of the vulnerability and affected file(s)
- Minimal steps to reproduce
- Suggested fix (if available)

## Best Practices for Users

- Never commit `.env`, API keys (`GEMINI_API_KEY`, etc.), or private media assets.
- Keep `yt-dlp` and `ffmpeg` dependencies up to date.
