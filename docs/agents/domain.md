# Domain Doc Consumer Rules

**Layout:** single-context — one CONTEXT.md at the repo root, ADRs in docs/adr/.
**CONTEXT.md:** present at repo root — read it first for system context.
**ADR format:** docs/adr/YYYY-MM-DD-short-title.md
**Consumer rule:** agents read CONTEXT.md before writing code; ADRs explain past decisions.

## Before exploring, read these

- **`CONTEXT.md`** at the repo root for system context and domain vocabulary.
- **`docs/adr/`**: read ADRs that touch the area you're about to work in.

If any of these files don't exist, **proceed silently**. Don't flag their absence; don't suggest creating them upfront. The `/domain-modeling` skill creates them lazily when terms or decisions actually get resolved.

## Use the glossary's vocabulary

When your output names a domain concept (in an issue title, a refactor proposal, a hypothesis, a test name), use the term as defined in `CONTEXT.md`. Don't drift to synonyms the glossary explicitly avoids.

If the concept you need isn't in the glossary yet, that's a signal: either you're inventing language the project doesn't use (reconsider) or there's a real gap (note it for `/domain-modeling`).

## Flag ADR conflicts

If your output contradicts an existing ADR, surface it explicitly rather than silently overriding:

> _Contradicts ADR-0007 (event-sourced orders), but worth reopening because…_
