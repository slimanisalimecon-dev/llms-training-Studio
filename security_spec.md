# Security Specification — Firestore Rules TDD

## 1. Data Invariants
1. Default-deny catch-all at root (`allow read, write: if false`).
2. `users/{userId}` stores PII (`email`) and is strictly isolated to `request.auth.uid == userId` or `isAdmin()`.
3. Users cannot self-assign `role` other than `'member'` during creation and cannot alter `role`, `uid`, or `createdAt`.
4. `projects/{projectId}` requires `ownerId == request.auth.uid`, strict key allowlists, bounded string sizes, `isValidId(projectId)`, and server timestamps (`request.time`).
5. `projects/{projectId}/artifacts/{artifactId}` enforces the Master Gate (`get()` on parent project verifying ownership) plus immutable `ownerId`, `projectId`, and `createdAt`.
6. All `allow list` queries evaluate `resource.data` directly (zero blanket `isSignedIn()` reads).
7. Every write requires `request.auth.token.email_verified == true`.
8. `/admins/{adminUid}` is strictly read-only to the owner and completely non-writable from client SDKs.

## 2. The Dirty Dozen Adversarial Payloads
1. Unauthenticated read on `/users/u1` → DENIED.
2. Unauthenticated write on `/projects/p1` → DENIED.
3. User A reading User B's `/users/userB` PII doc → DENIED.
4. User creating `/users/u1` with `"role": "admin"` → DENIED.
5. User updating `/users/u1` with ghost field `"isVerified": true` → DENIED.
6. Unverified email user (`email_verified: false`) creating `/projects/p1` → DENIED.
7. Spoofed `ownerId` creating `/projects/p1` with `ownerId: "victim"` → DENIED.
8. Oversized ID poisoning on `/projects/${"a".repeat(200)}` → DENIED.
9. Updating `/projects/p1` with forged `createdAt` or changed `ownerId` → DENIED.
10. Creating `/projects/otherProj/artifacts/a1` under another user's project → DENIED.
11. Creating `/projects/p1/artifacts/a1` with invalid `method: "HACKED"` → DENIED.
12. Client writing to `/admins/u1` → DENIED.
