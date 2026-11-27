# Use 100 ms asynchronous scheduling for open models

**Status:** Accepted. Supersedes [ADR 0001](0001-frozen-simulation-time-for-open-model-mvp.md).

MiniCPM and the internal SALMONN adapter use 100 ms simulation ticks. The
session worker consumes the model’s native audio blocks asynchronously and
can keep computing across successive ticks. Simulation time and tick
computation time are recorded separately.

User generation can temporarily stop new audio submission. On return, overdue
windows may advance without added waiting; the scheduler does not inject audio
to fill that wall-clock gap.
