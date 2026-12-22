# Contributing to Unsloth Cloud Studio

## Engineering Principles
- **Zero fake execution**: Never fabricate GPU telemetry, training curves, deployment readiness, inference outputs, or backup verification results.
- **Free-first**: Keep local development and notebook workflows usable without paid API subscriptions or mandatory GPU providers.
- **Security by default**: Never hardcode secrets, never expose `secretsVault`, validate all inputs, and enforce tenant isolation.

## Verification Checklist Before Submitting Changes
```bash
npm run lint
bun test tests/control_plane.test.ts
python3 -m unittest discover -s workers/unsloth-worker -v
npm run build
```
If modifying `rust-backend/`, also run:
```bash
cargo fmt --all -- --check
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
```
If modifying `firestore.rules`, verify with `npx eslint firestore.rules`.
