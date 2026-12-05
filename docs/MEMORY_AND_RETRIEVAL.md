# JagX Memory and Retrieval

The first memory layer is an opt-in local SQLite component. It is intentionally separate from the training corpus and model fine-tuning code.

## Guarantees in this version

- Saving requires an explicit consent flag; a missing or false flag rejects the write.
- Every read, export, and delete is scoped to a user identifier supplied by the trusted application layer.
- Search is bounded and local, using simple lexical overlap. It is a baseline retriever, not semantic vector search.
- Records may have a retention period and can be exported or deleted by their owner.
- The module does not automatically ingest chat history and does not add memories to training datasets.

## Integration requirements

1. Derive user_id from authenticated server-side identity. Never trust a user_id supplied freely by a client request.
2. Ask for clear, revocable consent before each memory-saving feature is enabled. Do not treat a chat message as blanket consent.
3. Keep the database outside training-data directories and do not export it into model training without a separate, informed opt-in and data review.
4. Apply filesystem permissions and encrypted-at-rest storage at deployment level. This SQLite implementation does not encrypt database contents itself.
5. Add authenticated API endpoints, audit logging, backup controls, and deletion propagation before production deployment.

This is a storage and retrieval primitive, not a complete user-memory product or security boundary. The current implementation does not provide semantic embeddings, cross-device sync, authenticated identity, encryption, or automatic deletion from external backups.
