# JagX Intelligence — Safety, Data and Governance

## Purpose

JagX Intelligence is intended to support education, research, engineering, accessibility, productivity, defensive security and responsible scientific work. Capabilities that affect people, public infrastructure or physical systems require proportionate safeguards.

## Permission model

Use explicit, server-enforced capability scopes:

- **Read:** access only to data the requesting user is authorized to read.
- **Research:** retrieve and analyze approved sources.
- **Create:** produce drafts, code, media and files in a sandbox.
- **Execute:** run allowlisted code or workflows in an isolated environment.
- **Operate:** interact with specifically approved devices in controlled environments.
- **Critical action:** require explicit human authorization, independent checks and a complete audit record.

An agent cannot change its own role, grant itself credentials, disable logging or approve its own high-impact action.

## Tool safety

- Register tools with typed input schemas, scopes, risk labels and timeouts.
- Apply least privilege and short-lived credentials.
- Use sandboxing for generated code.
- Require confirmation before external writes, deployment, financial transactions, sending communications or modifying user data.
- Log action metadata without storing secrets or unnecessary personal content.
- Provide cancellation and rollback where technically possible.

## Data governance

Every dataset must have:
- Source and collection date.
- Licence/permission basis and permitted uses.
- Data owner or responsible steward.
- Description of collection and preprocessing.
- PII and sensitive-data handling assessment.
- Deduplication and quality checks.
- Train/validation/test separation and contamination review.
- Retention and deletion policy.

Do not ingest private messages, account data, medical records or other sensitive personal information into training datasets by default. Obtain explicit informed consent where required and honor applicable law and deletion obligations.

## Human oversight and high-impact domains

- Medical, legal, financial and public-safety outputs are decision support, not a substitute for qualified professionals or due process.
- Forensic systems may organize evidence and surface investigative leads, but must not declare a person guilty or identify a suspect solely from a model prediction.
- Facial recognition and biometric matching require a separate legal, necessity, proportionality and accuracy review; do not use it for mass surveillance or automated adverse decisions.
- Defensive security tools must be authorized and scoped to systems the operator owns or is permitted to test.
- Robotics, vehicles and aerospace systems begin in simulation. Physical control requires independent safety mechanisms, trained operators, emergency stops and formal testing.
- Do not build autonomous weapons targeting or attack-execution capabilities.

## Model release governance

Each release should publish:
- Model card and data card.
- Intended and prohibited uses.
- Evaluation results and test conditions.
- Known limitations and failure modes.
- Security and safety review summary.
- Version, artifact hashes and rollback plan.

## Incident response

Provide a documented way to report unsafe outputs, privacy incidents, security issues and physical-safety failures. Preserve only the evidence needed for investigation, restrict access and record remediation.
