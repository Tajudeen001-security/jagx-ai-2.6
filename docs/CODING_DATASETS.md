# Training JagX to build software

Software engineering is a first-class target capability, not just code completion.
The training corpus should teach the model to plan, implement, test, debug and
explain complete projects across different platforms.

## Coverage to build

- Web: semantic HTML, accessible CSS, JavaScript, TypeScript, frontend frameworks,
  responsive design, browser APIs and performance.
- Backend: Python, Node.js, REST APIs, authentication, validation, background
  jobs, observability and secure error handling.
- Data: SQL, schema design, migrations, indexing, backups and access controls.
- Mobile and desktop: Android, iOS, cross-platform UI, packaging and release
  workflows, with platform-specific limitations clearly represented.
- Games and graphics: game loops, input, physics basics, assets, performance and
  packaging using Python/C++ and established engines.
- Engineering practice: Git, project structure, architecture decisions, tests,
  debugging, refactoring, documentation and deployment planning.
- Security: threat modelling, secret handling, least privilege, dependency
  hygiene, safe file handling and secure defaults.

Include examples in Nigerian and other African contexts where relevant: low
bandwidth, offline-first behavior, affordable devices, local payment constraints,
regional language UX, accessibility and locally meaningful content. Do not
assume all African users share one language, culture or infrastructure profile.

## Instruction dataset format

Prefer reviewed JSONL supervised examples, one object per line:

```json
{"id":"web-0001","task":"Create a responsive landing page for a community library","context":{"platform":"web","stack":["HTML","CSS","JavaScript"],"constraints":["offline-first","mobile responsive"]},"files":[{"path":"index.html","content":"..."}],"tests":["The page has a main landmark","The layout works at 360px width"],"explanation":"...","language":"en","license":"documented-permission","source":"team-authored"}
```

Every record needs a stable ID, task, expected output, source, licence or
permission, and review status. Keep private credentials, personal data and
unlicensed repository code out. For code copied from a third-party project,
verify that the licence permits the intended training use and preserve required
attribution. Keep train and evaluation projects separate by project/source to
avoid leakage.

## Evaluation before claiming coding ability

Build a versioned held-out suite with:
- New project creation from written requirements.
- Multi-file edits that preserve existing behavior.
- Unit and integration test generation.
- Bug diagnosis from a reproducible failing test.
- API validation and database schema tasks.
- Accessibility and responsive UI checks.
- Security tasks involving secrets, injection, path traversal and unsafe shell use.
- Clear refusal or clarification when requirements are incomplete or destructive.
- Offline tasks that must not request internet.
- Tasks that require current external docs, where JagX must explain the need and
  request per-task permission before network access.

Score builds with actual tests and human review, not string similarity alone.
Record pass rate, regressions, security findings, runtime, model/checkpoint hash,
dataset version and hardware. Do not train on the held-out benchmark prompts.

## Current status

The repository now has safe local workspace inspection and simple offline web
and Python project starters. It does not yet provide autonomous multi-file
editing, safe test execution, or production-grade application generation.
Those capabilities must be implemented with explicit workspace boundaries,
approval gates and tests before being advertised as complete.
