# App safety fixes

Worker `w/app-safety`, 2026-10-12. Scope: application shutdown, aborted
clipboard delivery, and repeated HTTP request cancellation (review R1/R2/R4).
ASR hints stay off. Fusion policy R3 belongs to the fusion owner.

Shutdown publishes a threading event before acquiring the final-delivery lock.
Delivery checks that event during modifier waits and before clipboard/key effects;
the lock still serializes delivery with shutdown. Native inference is drained,
not forcibly interrupted. The model worker retains its existing owner thread,
per-call GPU lifetime, and accepted-work shutdown behavior.

Async worker calls absorb repeated cancellation while their native future runs,
then propagate cancellation after completion, including failed native jobs. This
keeps the HTTP admission gate and health busy state held through native work.

Initial verification: eight independent close/cancellation/model-lifecycle cases
passed with `--runxfail` in 0.81 seconds; Ruff passed. Clipboard rollback and full
verification are still pending in this first commit. Offline injected services
only; no model, microphone, real clipboard, or key operations measured.
